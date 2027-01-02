"""Holds an answer to a form: any JSON object, or one that fits a JSON schema.

A form is a grammar over bytes (grammar.mojo). While the model writes, `TextForm` knows everything that may come next, and its `pick` takes
the likeliest token that fits it. So the answer can always be read by a program, whatever the model would rather say.
"""

from std.collections import Dict

from base.json import *
from text.grammar import ALL, ANY, Grammar, NAMED, ONE
from text.picking import Picker, likeliest
from text.pieces import Says
from text.readers import AnswerReader
from text.schema import Schema
from text.tokenizer import Tokenizer

comptime LONGEST_HEADER = 32  # tokens of a header that still make sense
comptime END = 0  # the empty stack: the answer may end here
comptime NOWHERE = -1
comptime NO_TEXT = -2  # a token that is no text, but may come


struct TextForm(Movable):
    """Everything that may come next in a grammar. A state is a set of stacks: what is still to be written, nearest first."""

    var g: Grammar
    var can: List[Bool]  # whether a text fits a piece of it at all; the others are never begun, so there is always a way on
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
        var g = Grammar()
        var form = g.object
        if schema.exists():
            var s = Schema(schema)
            form = s.of(g, schema)
        self = Self(g^, [form])
        self.state = self.begin(form)

    def __init__(out self, var g: Grammar, forms: List[Int]) raises:
        """`forms`: the pieces of `g` that something can `begin` with."""
        self.g = g^
        self.can = self.g.endings()
        for form in forms:
            if not self.can[form]:
                raise Error("no answer can fit the schema")
        self.tops = [-1]
        self.rests = [-1]
        self.stacks = Dict[Int, Int]()
        self.states = List[List[Int]]()
        self.numbers = Dict[String, Int]()
        self.after_ = Dict[Int, Int]()
        self.state = 0
        self.begun = False
        self.called = False

    def begin(mut self, form: Int) -> Int:
        """The state before anything of this piece is written."""
        var first = self.push(form, END)
        return self.spread([first])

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
                    if self.can[p]:
                        todo.append(self.push(p, rest))
            else:
                if self.g.all[top].low == 0:
                    todo.append(rest)
                if self.g.all[top].high != 0 and self.can[self.g.all[top].parts[0]]:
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
            if not self.called and not self.begun and not reader.has_called():  # no end without an answer
                var after_call = reader.kind == Says.ARGUMENTS or not reader.family.headers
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
            var token = picker.among(logits, fitting)
            for i in range(len(fitting)):
                if fitting[i] == token and states[i] != NO_TEXT:
                    self.state = states[i]
                    self.begun = True
            self.called = token == marks[1]  # a call has a form of its own
            return token
        raise Error("no token fits the form")
