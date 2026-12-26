"""Holds an answer to a form: any JSON object, or one that fits a JSON schema.

A form is a grammar over bytes, made of the small pieces below. While the model writes, `Form` knows everything that may come next, and
`Form.pick` takes the likeliest token that fits it. So the answer can always be read by a program, whatever the model would rather say.
"""

from std.collections import Dict

from base.json import *
from text.pieces import ARGUMENTS
from text.picking import Picker, likeliest
from text.readers import AnswerReader
from text.tokenizer import Tokenizer

# The pieces' kinds
comptime LONGEST_HEADER = 32  # tokens of a header that still make sense
comptime ONE = 0  # one byte out of a set
comptime ALL = 1  # all parts, one after the other
comptime ANY = 2  # one of the parts
comptime TIMES = 3  # the part, `low` to `high` times; the part must not be empty
comptime NAMED = 4  # what stands under a name, so that a form can contain itself
comptime ALWAYS = -1  # as `high`: as often as it likes


struct Part(Copyable, Movable):
    var kind: Int
    var parts: List[Int]
    var low: Int
    var high: Int
    var set: SIMD[DType.uint64, 4]  # of bytes
    var less: Int  # TIMES: the same after one of them, once it was needed

    def __init__(out self, kind: Int, var parts: List[Int] = [], low: Int = 0, high: Int = 0):
        self.kind = kind
        self.parts = parts^
        self.low = low
        self.high = high
        self.set = SIMD[DType.uint64, 4](0)
        self.less = -1

    def has(self, b: Int) -> Bool:
        return self.set[b >> 6] >> UInt64(b & 63) & 1 == 1


struct Grammar(Movable):
    """The pieces, by number."""

    var all: List[Part]
    var nothing: Int
    var space: Int
    var colon: Int
    var comma: Int
    var character: Int
    var string: Int
    var integer: Int
    var number: Int
    var value: Int  # any JSON value
    var object: Int  # any JSON object

    def __init__(out self):
        self.all = List[Part]()
        self.nothing = 0
        self.space = 0
        self.colon = 0
        self.comma = 0
        self.character = 0
        self.string = 0
        self.integer = 0
        self.number = 0
        self.value = 0
        self.object = 0
        self.nothing = self.every([])
        var more = self.one([(0x80, 0xBF)])  # UTF-8: the bytes after a character's first
        var digit = self.one([(48, 57)])
        var hex = self.one([(48, 57), (65, 70), (97, 102)])
        self.character = self.any([
            self.one([(0x20, 0x21), (0x23, 0x5B), (0x5D, 0x7F)]),
            self.every([self.one([(0xC2, 0xDF)]), more]),
            self.every([self.one([(0xE0, 0xE0)]), self.one([(0xA0, 0xBF)]), more]),
            self.every([self.one([(0xE1, 0xEC), (0xEE, 0xEF)]), more, more]),
            self.every([self.one([(0xED, 0xED)]), self.one([(0x80, 0x9F)]), more]),
            self.every([self.one([(0xF0, 0xF0)]), self.one([(0x90, 0xBF)]), more, more]),
            self.every([self.one([(0xF1, 0xF3)]), more, more, more]),
            self.every([self.one([(0xF4, 0xF4)]), self.one([(0x80, 0x8F)]), more, more]),
            self.every([self.text("\\"), self.any([self.text(c) for c in letters_of('"\\/bfnrt')])]),
            self.every([self.text("\\u"), hex, hex, hex, hex]),
        ])
        var one_to_nine = self.one([(49, 57)])
        self.integer = self.every([
            self.maybe(self.text("-")),
            self.any([self.text("0"), self.every([one_to_nine, self.times(digit, 0, ALWAYS)])]),
        ])
        var e = self.every([self.one([(69, 69), (101, 101)]), self.maybe(self.one([(43, 43), (45, 45)])), self.times(digit, 1, ALWAYS)])
        self.number = self.every([self.integer, self.maybe(self.every([self.text("."), self.times(digit, 1, ALWAYS)])), self.maybe(e)])
        # not without end, or a model may never stop
        self.space = self.any([self.nothing, self.text(" "), self.every([self.text("\n"), self.times(self.text(" "), 0, 40)])])
        self.colon = self.every([self.text(":"), self.space])
        self.comma = self.every([self.text(","), self.space])
        self.string = self.quoted(0, ALWAYS)
        self.value = self.add(Part(NAMED, [0]))
        self.object = self.inside("{", "}", self.listed(self.every([self.string, self.colon, self.value]), 0, ALWAYS))
        var anything = self.any([
            self.object,
            self.inside("[", "]", self.listed(self.value, 0, ALWAYS)),
            self.string,
            self.number,
            self.text("true"),
            self.text("false"),
            self.text("null"),
        ])
        self.all[self.value].parts[0] = anything

    # Making pieces

    def add(mut self, var p: Part) -> Int:
        self.all.append(p^)
        return len(self.all) - 1

    def one(mut self, ranges: List[Tuple[Int, Int]]) -> Int:
        var p = Part(ONE)
        for r in ranges:
            for b in range(r[0], r[1] + 1):
                p.set[b >> 6] |= UInt64(1) << UInt64(b & 63)
        return self.add(p^)

    def text(mut self, s: String) -> Int:
        var parts = List[Int]()
        for b in s.as_bytes():
            parts.append(self.one([(Int(b), Int(b))]))
        return self.every(parts^)

    def every(mut self, var parts: List[Int]) -> Int:
        return self.add(Part(ALL, parts^))

    def any(mut self, var parts: List[Int]) -> Int:
        return self.add(Part(ANY, parts^))

    def maybe(mut self, part: Int) -> Int:
        return self.any([self.nothing, part])

    def times(mut self, part: Int, low: Int, high: Int) -> Int:
        return self.add(Part(TIMES, [part], low, high))

    def after_one(mut self, i: Int) -> Int:
        """A repeated piece after one of its times."""
        if self.all[i].low == 0 and self.all[i].high == ALWAYS:
            return i
        if self.all[i].less < 0:
            var p = self.all[i].copy()
            p.low = max(p.low - 1, 0)
            if p.high != ALWAYS:
                p.high -= 1
            var n = self.add(p^)
            self.all[i].less = n
        return self.all[i].less

    def quoted(mut self, low: Int, high: Int) -> Int:
        return self.every([self.text('"'), self.times(self.character, low, high), self.text('"')])

    def inside(mut self, open: String, close: String, content: Int) -> Int:
        return self.every([self.text(open), self.space, content, self.space, self.text(close)])

    def listed(mut self, item: Int, low: Int, high: Int) -> Int:
        """`low` to `high` of them, with commas between."""
        if high != ALWAYS and (high < low or high == 0):
            return self.nothing
        var more = self.times(self.every([self.comma, item]), max(low - 1, 0), high if high == ALWAYS else high - 1)
        var some = self.every([item, more])
        return some if low else self.maybe(some)


def letters_of(s: String) -> List[String]:
    var out = List[String]()
    for b in s.as_bytes():
        out.append(chr(Int(b)))
    return out^


# What would need a check that is not made here
comptime UNKNOWN = "pattern minimum maximum exclusiveMinimum exclusiveMaximum multipleOf uniqueItems contains minProperties maxProperties patternProperties propertyNames dependentRequired dependentSchemas if then else not unevaluatedProperties unevaluatedItems"


struct Schema(Movable):
    """Turns a JSON schema into a form. An object's parts come in the schema's order. What it asks for that is not checked here is an
    error: better to say so than to give an answer that may break it."""

    var whole: Value
    var names: Dict[String, Int]
    var depth: Int

    def __init__(out self, schema: Value):
        self.whole = schema.copy()
        self.names = Dict[String, Int]()
        self.depth = 0

    def of(mut self, mut g: Grammar, s: Value) raises -> Int:
        self.depth += 1
        if self.depth > 2 * DEEPEST:
            raise Error("the schema is too deep")
        var made = self.one(g, s)
        self.depth -= 1
        return made

    def one(mut self, mut g: Grammar, s: Value) raises -> Int:
        if (s.kind == BOOL and s.true()) or (s.kind == OBJECT and len(s) == 0):
            return g.value
        if s.kind != OBJECT:
            raise Error("the schema ", s.json(), " cannot be used")
        for word in String(UNKNOWN).split(" "):
            if String(word) in s:
                raise Error("the schema's '", word, "' is not supported")
        if "$ref" in s:
            return self.named(g, s["$ref"].text)
        if "const" in s:
            return g.text(s["const"].json())
        if "enum" in s:
            var all = List[Int]()
            for v in s["enum"].items[]:
                all.append(g.text(v.json()))
            return g.any(all^)
        for choice in ["anyOf", "oneOf", "allOf"]:
            if choice in s:
                var options = s[choice]
                if choice == "allOf" and len(options) > 1:
                    raise Error("the schema's 'allOf' with more than one part is not supported")
                var all = List[Int]()
                for x in options.items[]:
                    all.append(self.of(g, x))
                return g.any(all^)
        var kinds = List[String]()
        var type = s.get("type")
        if type.kind == TEXT:
            kinds.append(type.text)
        elif type.true():
            for x in type.items[]:
                kinds.append(x.text)
        else:
            if "minLength" in s or "maxLength" in s:
                kinds.append("string")
            if "items" in s or "prefixItems" in s or "minItems" in s or "maxItems" in s:
                kinds.append("array")
            if "properties" in s or "required" in s or "additionalProperties" in s:
                kinds.append("object")
        if len(kinds) == 0:
            return g.value
        var all = List[Int]()
        for kind in kinds:
            all.append(self.typed(g, kind, s))
        return g.any(all^)

    def named(mut self, mut g: Grammar, name: String) raises -> Int:
        if name not in self.names:
            var here = g.add(Part(NAMED, [g.nothing]))  # known before it is made, as it may contain itself
            self.names[name] = here
            var found = self.whole.copy()
            for part in name.removeprefix("#").split("/"):
                if not part:
                    continue
                var key = String(part).replace("~1", "/").replace("~0", "~")
                if key not in found:
                    raise Error("the schema has no '", name, "'")
                found = found.get(key)
            var made = self.of(g, found)
            g.all[here].parts[0] = made
        return self.names[name]

    def typed(mut self, mut g: Grammar, kind: String, s: Value) raises -> Int:
        if kind == "object":
            return self.object(g, s)
        if kind == "array":
            var low = s.get("minItems").number
            var high = s.get("maxItems").number if s.get("maxItems").exists() else ALWAYS
            var first = s.get("prefixItems")
            if first.true():  # all of them, even where the schema would let the last ones go
                var n = len(first)
                var others = s.get("items")
                if (others.exists() and not (others.kind == BOOL and not others.true())) or n < low or (high > 0 and n > high):
                    raise Error("the schema's 'prefixItems' with other items after them is not supported")
                var forms = List[Tuple[Int, Bool]]()
                for x in first.items[]:
                    forms.append((self.of(g, x), True))
                return g.inside("[", "]", in_order(g, forms, -1))
            var one = self.of(g, s.get("items") if "items" in s else Value.of(True))
            return g.inside("[", "]", g.listed(one, low, high))
        if kind == "string":
            var longest = s.get("maxLength")
            return g.quoted(s.get("minLength").number, longest.number if longest.exists() else ALWAYS)
        if kind == "number":
            return g.number
        if kind == "integer":
            return g.integer
        if kind == "null":
            return g.text("null")
        if kind == "boolean":
            return g.any([g.text("true"), g.text("false")])
        raise Error("the schema's type '", kind, "' is not known")

    def object(mut self, mut g: Grammar, s: Value) raises -> Int:
        var parts = s.get("properties")
        var must = s.get("required")
        var more = s.get("additionalProperties")
        var names = List[String]()
        for m in must.items[]:
            names.append(m.text)
            if m.text not in parts:
                raise Error("the schema requires '", m.text, "' without describing it")
        if not parts.true() and not more.exists():
            return g.object
        var pairs = List[Tuple[Int, Bool]]()
        for i in range(len(parts)):
            var name = parts.keys[][i]
            var form = self.of(g, parts[i])
            pairs.append((g.every([g.text(Value.of(name).json()), g.colon, form]), name in names))
        var others = -1
        if more.exists() and not (more.kind == BOOL and not more.true()):
            var form = self.of(g, more)
            others = g.every([g.string, g.colon, form])
        return g.inside("{", "}", in_order(g, pairs, others))


def in_order(mut g: Grammar, items: List[Tuple[Int, Bool]], others: Int) -> Int:
    """`items`: (form, whether it must be there), then any number of `others` (-1: none); with commas between."""
    # built from the last to the first: what may follow if something came before, and if nothing did
    var after = g.times(g.every([g.comma, others]), 0, ALWAYS) if others >= 0 else g.nothing
    var begin = g.listed(others, 0, ALWAYS) if others >= 0 else g.nothing
    for i in range(len(items) - 1, -1, -1):
        var here = g.every([g.comma, items[i][0], after])
        var first = g.every([items[i][0], after])
        if items[i][1]:
            after = here
            begin = first
        else:
            after = g.any([here, after])
            begin = g.any([first, begin])
    return begin


comptime END = 0  # the empty stack: the answer may end here
comptime NOWHERE = -1
comptime NO_TEXT = -2  # a token that is no text, but may come


struct Form(Movable):
    """Everything that may come next in a grammar. A state is a set of stacks: what is still to be written, nearest first."""

    var g: Grammar
    var tops: List[Int]  # a stack is its top piece, and the stack below it
    var rests: List[Int]
    var stacks: Dict[Int, Int]  # top << 32 | rest -> its number
    var states: List[List[Int]]
    var numbers: Dict[String, Int]  # a state's stacks as a text -> its number
    var after_: Dict[Int, Int]  # state << 8 | byte -> the state after it
    var state: Int
    var begun: Bool
    var called: Bool

    def __init__(out self, schema: Value) raises:
        """`schema`: MISSING for any object."""
        self.g = Grammar()
        var form = self.g.object
        if schema.exists():
            var s = Schema(schema)
            form = s.of(self.g, schema)
        self.tops = [-1]
        self.rests = [-1]
        self.stacks = Dict[Int, Int]()
        self.states = List[List[Int]]()
        self.numbers = Dict[String, Int]()
        self.after_ = Dict[Int, Int]()
        self.state = 0
        self.begun = False
        self.called = False
        var first = self.push(form, END)
        self.state = self.spread([first])

    def push(mut self, top: Int, rest: Int) -> Int:
        var key = top << 32 | rest
        var known = self.stacks.get(key, -1)
        if known >= 0:
            return known
        self.tops.append(top)
        self.rests.append(rest)
        self.stacks[key] = len(self.tops) - 1
        return len(self.tops) - 1

    def spread(mut self, var todo: List[Int]) -> Int:
        """Opens what lies on top until every stack begins with a byte, or is empty. Returns the state's number."""
        var seen = Dict[Int, Int]()
        var out = List[Int]()
        while len(todo):
            var stack = todo.pop()
            if stack in seen:
                continue
            seen[stack] = 1
            if stack == END:
                out.append(stack)
                continue
            var top = self.tops[stack]
            var rest = self.rests[stack]
            var kind = self.g.all[top].kind
            if kind == ONE:
                out.append(stack)
            elif kind == ALL:
                var parts = self.g.all[top].parts.copy()
                for i in range(len(parts) - 1, -1, -1):
                    rest = self.push(parts[i], rest)
                todo.append(rest)
            elif kind == ANY or kind == NAMED:
                var parts = self.g.all[top].parts.copy()
                for p in parts:
                    todo.append(self.push(p, rest))
            else:
                if self.g.all[top].low == 0:
                    todo.append(rest)
                if self.g.all[top].high != 0:
                    var less = self.g.after_one(top)
                    var again = self.push(less, rest)
                    todo.append(self.push(self.g.all[top].parts[0], again))
        sort(out)
        var name = String()
        for s in out:
            name += String(s) + " "
        var known = self.numbers.get(name, -1)
        if known >= 0:
            return known
        self.states.append(out^)
        self.numbers[name] = len(self.states) - 1
        return len(self.states) - 1

    def after(mut self, from_: Int, written: Span[UInt8, _]) -> Int:
        """The state after these bytes, or NOWHERE if they do not fit."""
        var state = from_
        for b in written:
            var key = state << 8 | Int(b)
            var next = self.after_.get(key, -2)
            if next == -2:
                var rests = List[Int]()
                for stack in self.states[state]:
                    if stack != END and self.g.all[self.tops[stack]].has(Int(b)):
                        rests.append(self.rests[stack])
                next = self.spread(rests^) if len(rests) else NOWHERE
                self.after_[key] = next
            state = next
            if state == NOWHERE:
                break
        return state

    def fits(mut self, tok: Tokenizer, token: Int, marks: Tuple[Int, Int]) -> Int:
        """The state after this token, NO_TEXT, or NOWHERE."""
        if token in tok.answer_ends:
            return NO_TEXT if END in self.states[self.state] else NOWHERE
        if tok.is_mark(token):
            return NO_TEXT if (token == marks[0] or token == marks[1]) and not self.begun else NOWHERE
        var written = tok.word(token)
        return self.after(self.state, written) if len(written) else NOWHERE

    def pick(mut self, logits: Span[Float32, MutUntrackedOrigin], tok: Tokenizer, reader: AnswerReader, marks: Tuple[Int, Int], mut picker: Picker) raises -> Int:
        """Picks a token like `picker`, but in the answer only one that fits. `reader` says what is being written. `marks`: those of a
        thought and of a call that may come instead of the answer's beginning, or -1."""
        if reader.family.headers and reader.inside and len(reader.inside.value()) >= LONGEST_HEADER:
            return reader.close  # it has lost its way in there
        if self.called or not reader.answering():
            if not self.called and not self.begun:  # no end without an answer
                var after_call = reader.kind == ARGUMENTS or not reader.family.headers
                for end in tok.ends:
                    if not after_call or end in tok.answer_ends:
                        logits[end] = Float32.min
            return picker.pick(logits)
        for n in [16, 1024, len(logits)]:  # nearly always one of the first few fits
            var fitting = List[Int]()
            var states = List[Int]()
            for token in likeliest(logits, n):
                var state = self.fits(tok, token, marks)
                if state != NOWHERE:
                    fitting.append(token)
                    states.append(state)
                    if not picker.chance:
                        break
            if len(fitting) == 0:
                continue
            var token = fitting[0]
            if picker.chance and len(fitting) > 1:
                var kept = List[Float32]()
                for t in fitting:
                    kept.append(logits[t])
                Pointer(to=logits)[].fill(Float32.min)
                for i in range(len(fitting)):
                    logits[fitting[i]] = kept[i]
                token = picker.pick(logits)
            for i in range(len(fitting)):
                if fitting[i] == token and states[i] != NO_TEXT:
                    self.state = states[i]
                    self.begun = True
            self.called = token == marks[1]  # a call has a form of its own
            return token
        raise Error("no token fits the form")
