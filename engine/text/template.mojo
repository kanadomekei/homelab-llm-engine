"""Runs a model's chat template. models/shared/tokens.py has parsed it with jinja2, so here it is a tree of lists: [kind, field...].

It behaves like jinja2, down to what Python does with missing keys, for all that the templates of our models use. Anything else is an
error with a name, never a wrong text.
"""

from std.ffi import external_call

from base.json import *
from base.system import zero

comptime METHOD = 8  # a function that belongs to a value: its name, and the value as the only item
comptime MACRO = 9  # its tree is the only item

comptime GO_ON = 0
comptime BREAK = 1
comptime CONTINUE = 2

comptime OF_OBJECT = [
    "items",
    "keys",
    "values",
    "get",
    "copy",
    "pop",
    "update",
    "clear",
    "popitem",
    "setdefault",
    "fromkeys",
]
comptime OF_TEXT = [
    "split",
    "strip",
    "lstrip",
    "rstrip",
    "startswith",
    "endswith",
    "upper",
    "lower",
    "replace",
]


def is_space(c: Int) -> Bool:
    """As Python's str.isspace."""
    if c < 128:
        return 9 <= c <= 13 or 28 <= c <= 32
    return c in (0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000) or 0x2000 <= c <= 0x200A


def letters(text: String) -> List[String]:
    var out = List[String]()
    var s = text.as_bytes()
    var i = 0
    while i < len(s):
        var n = max(letter_length(s, i), 1)
        out.append(text_of(s[i : i + n]))
        i += n
    return out^


def strip(text: String, chars: Optional[String] = None, left: Bool = True, right: Bool = True) -> String:
    """As Python's str.strip."""
    var all = letters(text)
    var a = 0
    var b = len(all)

    def goes(c: String) {imm} -> Bool:
        if chars:
            return c in chars.value()
        return is_space(letter_at(c.as_bytes(), 0, c.byte_length()))

    while left and a < b and goes(all[a]):
        a += 1
    while right and a < b and goes(all[b - 1]):
        b -= 1
    var out = String()
    for i in range(a, b):
        out += all[i]
    return out^


def split(text: String, by: String) -> List[String]:
    var out = List[String]()
    for part in text.split(by):
        out.append(String(part))
    return out^


def now(form: String) -> String:
    var t: List[Int] = [external_call["time", Int](0)]
    var parts = List[Int](length=16, fill=0)  # a struct tm
    _ = external_call["localtime_r", Int](Int(t.unsafe_ptr()), Int(parts.unsafe_ptr()))
    var out = List[UInt8](length=200, fill=0)
    var z = zero(form)
    var n = external_call["strftime", Int](Int(out.unsafe_ptr()), 200, Int(z.unsafe_ptr()), Int(parts.unsafe_ptr()))
    _ = t^
    _ = parts^
    _ = z^
    return text_of(Span(out)[:n])


def python_text(v: Value, inside: Bool = False) -> String:
    """As Python's str(v), and repr(v) `inside` a list."""
    if v.kind == TEXT:
        if not inside:
            return v.text
        var mark = '"' if "'" in v.text and '"' not in v.text else "'"
        return mark + v.text.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r").replace(mark, "\\" + mark) + mark
    if v.kind == BOOL:
        return "True" if v.number else "False"
    if v.kind == NONE:
        return "None"
    if v.kind == INT:
        return String(v.number)
    if v.kind == REAL:
        return v.text
    if v.kind == LIST or v.kind == OBJECT:
        var out = String("[" if v.kind == LIST else "{")
        for i in range(len(v)):
            if i:
                out += ", "
            if v.kind == OBJECT:
                out += python_text(Value.of(v.keys[][i]), True) + ": "
            out += python_text(v[i], True)
        return out + ("]" if v.kind == LIST else "}")
    return ""


def items_of(v: Value) raises -> List[Value]:
    """What a loop over a value gives."""
    var out = List[Value]()
    if v.kind == LIST:
        return v.items[].copy()
    if v.kind == OBJECT:
        for k in v.keys[]:
            out.append(Value.of(k))
    elif v.kind == TEXT:
        for c in letters(v.text):
            out.append(Value.of(c))
    elif v.kind != MISSING:
        raise Error("the template loops over something that is no list")
    return out^


def pairs(v: Value) raises -> Value:
    if v.kind == MISSING:
        return new_list()
    if v.kind != OBJECT:
        raise Error("the template wants the items of something that is no object")
    var out = new_list()
    for i in range(len(v)):
        out.append(Value.of([Value.of(v.keys[][i]), v[i]]))
    return out^


def length(v: Value) raises -> Int:
    if v.kind == TEXT:
        return len(letters(v.text))
    if v.kind == LIST or v.kind == OBJECT:
        return len(v)
    if v.kind == MISSING:
        return 0
    raise Error("the template wants the length of something that has none")


def below(a: Value, b: Value) raises -> Bool:
    if a.kind == TEXT and b.kind == TEXT:
        return a.text < b.text
    if a.kind in (BOOL, INT, REAL) and b.kind in (BOOL, INT, REAL):
        return a.as_float() < b.as_float()
    raise Error("the template compares things that have no order")


def contains(all: Value, one: Value) raises -> Bool:
    if all.kind == TEXT:
        if one.kind != TEXT:
            raise Error("the template looks for something in a text that is no text")
        return one.text in all.text
    if all.kind == OBJECT:
        return one.kind == TEXT and one.text in all
    if all.kind == LIST:
        for i in range(len(all)):
            if all[i] == one:
                return True
        return False
    if all.kind == MISSING:
        return False
    raise Error("the template looks for something in a value that cannot hold anything")


struct Arguments(Movable, Sized):
    """What a function, a filter or a test is given."""

    var list: List[Value]
    var named: Value

    def __init__(out self):
        self.list = List[Value]()
        self.named = new_object()

    def __len__(self) -> Int:
        return len(self.list)

    def get(self, i: Int, name: String = "") -> Value:
        """By place or by name, or MISSING."""
        return self.list[i].copy() if i < len(self.list) else self.named.get(name)

    def text(self, i: Int, name: String = "") raises -> String:
        var v = self.get(i, name)
        if v.kind != TEXT:
            raise Error("the template gives a function something that is no text")
        return v.text


struct Running(Movable):
    """One run of a template."""

    var frames: List[Value]  # names and what they stand for: the whole template's, then those of the macro and the loops we are in
    var base: Int  # where the frames of this macro begin; the ones between are not to be seen

    def __init__(out self, variables: Value):
        self.frames = [variables.own()]
        self.base = 0

    # Names

    def look_up(self, name: String) -> Value:
        for i in range(len(self.frames) - 1, max(self.base, 1) - 1, -1):
            var v = self.frames[i].get(name)
            if name in self.frames[i]:
                return v^
        return self.frames[0].get(name)

    def assign(mut self, target: Value, var v: Value) raises:
        ref kind = target.items[][0].text
        if kind == "Name":
            self.frames[len(self.frames) - 1].put(target[1].text, v^)
        elif kind == "NSRef":
            var space = self.look_up(target[1].text)
            if space.kind != OBJECT:
                raise Error("the template has no namespace ", target[1].text)
            space.put(target[2].text, v^)
        elif kind == "Tuple":
            var parts = items_of(v)
            var names = target[1]
            if len(parts) != len(names):
                raise Error("the template unpacks a list of another length")
            for i in range(len(parts)):
                self.assign(names[i], parts[i].copy())
        else:
            raise Error("the template assigns to a ", kind)

    # What makes text

    def run(mut self, nodes: Value, mut out: String) raises -> Int:
        for i in range(len(nodes)):
            var then = self.one(nodes.items[][i], out)
            if then != GO_ON:
                return then
        return GO_ON

    def one(mut self, node: Value, mut out: String) raises -> Int:
        ref n = node.items[]
        ref kind = n[0].text
        if kind == "Output":
            ref parts = n[1].items[]
            for i in range(len(parts)):
                if parts[i].items[][0].text == "TemplateData":
                    out += parts[i].items[][1].text
                else:
                    out += python_text(self.value(parts[i]))
        elif kind == "If":
            if self.value(n[1]).true():
                return self.run(n[2], out)
            for i in range(len(n[3])):
                if self.value(n[3].items[][i].items[][1]).true():
                    return self.run(n[3].items[][i].items[][2], out)
            return self.run(n[4], out)
        elif kind == "For":
            return self.loop(node, out)
        elif kind == "Assign":
            self.assign(n[1], self.value(n[2]))
        elif kind == "AssignBlock":
            var made = String()
            _ = self.run(n[3], made)
            var v = Value.of(made^)
            if n[2].exists():
                v = self.filter(n[2], v^)
            self.assign(n[1], v^)
        elif kind == "Macro":
            var m = Value(MACRO)
            m.append(node.copy())
            self.frames[len(self.frames) - 1].put(n[1].text, m^)
        elif kind == "Scope":
            self.frames.append(new_object())
            var then = self.run(n[1], out)
            _ = self.frames.pop()
            return then
        elif kind == "ExprStmt":
            _ = self.value(n[1])
        elif kind == "Break":
            return BREAK
        elif kind == "Continue":
            return CONTINUE
        else:
            raise Error("the template uses ", kind, ", which is not known here")
        return GO_ON

    def loop(mut self, node: Value, mut out: String) raises -> Int:
        ref n = node.items[]
        if n[6].true():
            raise Error("the template has a loop that calls itself, which is not known here")
        var items = items_of(self.value(n[2]))
        if n[5].exists():  # for ... if
            var left = List[Value]()
            for x in items:
                self.frames.append(new_object())
                self.assign(n[1], x.copy())
                if self.value(n[5]).true():
                    left.append(x.copy())
                _ = self.frames.pop()
            items = left^
        if len(items) == 0:
            return self.run(n[4], out)
        for i in range(len(items)):
            var about = new_object()
            about.put("index", i + 1)
            about.put("index0", i)
            about.put("length", len(items))
            about.put("revindex", len(items) - i)
            about.put("revindex0", len(items) - i - 1)
            about.put("first", Value.of(i == 0))
            about.put("last", Value.of(i == len(items) - 1))
            about.put("previtem", items[i - 1].copy() if i else Value(MISSING))
            about.put("nextitem", items[i + 1].copy() if i + 1 < len(items) else Value(MISSING))
            self.frames.append(new_object())
            self.assign(n[1], items[i].copy())
            self.frames[len(self.frames) - 1].put("loop", about^)
            var then = self.run(n[3], out)
            _ = self.frames.pop()
            if then == BREAK:
                break
        return GO_ON

    # What makes values

    def value(mut self, node: Value) raises -> Value:
        ref n = node.items[]
        ref kind = n[0].text
        if kind == "Const":
            return n[1].copy()
        if kind == "TemplateData":
            return n[1].copy()
        if kind == "Name":
            return self.look_up(n[1].text)
        if kind == "Getattr":
            return attribute(self.value(n[1]), n[2].text)
        if kind == "Getitem":
            var v = self.value(n[1])
            if n[2].items[][0].text == "Slice":
                return self.slice(v, n[2])
            return item(v, self.value(n[2]))
        if kind == "Compare":
            var a = self.value(n[1])
            for i in range(len(n[2])):
                ref o = n[2].items[][i].items[]
                var b = self.value(o[2])
                if not compare(o[1].text, a, b):
                    return Value.of(False)
                a = b^
            return Value.of(True)
        if kind == "And" or kind == "Or":  # the value itself, as in Python
            var a = self.value(n[1])
            return self.value(n[2]) if a.true() == (kind == "And") else a^
        if kind == "Not":
            return Value.of(not self.value(n[1]).true())
        if kind == "Test":
            var v = self.value(n[1])
            var given = self.arguments(n[3], n[4])
            return Value.of(test(n[2].text, v, given))
        if kind == "Filter":
            return self.filter(node, self.value(n[1]))
        if kind == "Call":
            return self.call(node)
        if kind == "CondExpr":
            if self.value(n[1]).true():
                return self.value(n[2])
            return self.value(n[3]) if n[3].exists() else Value(MISSING)
        if kind == "List" or kind == "Tuple":
            var out = new_list()
            for i in range(len(n[1])):
                out.append(self.value(n[1].items[][i]))
            return out^
        if kind == "Dict":
            var out = new_object()
            for i in range(len(n[1])):
                ref pair = n[1].items[][i].items[]
                var name = self.value(pair[1])
                if name.kind != TEXT:
                    raise Error("the template makes an object with a key that is no text")
                out.put(name.text, self.value(pair[2]))
            return out^
        if kind == "Concat":
            var out = String()
            for i in range(len(n[1])):
                out += python_text(self.value(n[1].items[][i]))
            return Value.of(out^)
        if kind == "Neg":
            var v = self.value(n[1])
            return Value.of(-v.number) if v.kind == INT else Value.real(-v.as_float())
        if kind in ("Add", "Sub", "Mul", "Mod", "FloorDiv"):
            return calculate(kind, self.value(n[1]), self.value(n[2]))
        raise Error("the template uses ", kind, ", which is not known here")

    def slice(mut self, v: Value, node: Value) raises -> Value:
        """v[a:b:c] as in Python."""
        ref n = node.items[]
        var step = self.value(n[3]).number if n[3].exists() else 1
        if step == 0:
            raise Error("the template takes every 0th item")
        var all = items_of(v)
        var count = len(all)

        def bound(i: Int, low: Int, high: Int) {imm} -> Int:
            return max(low, min(high, i + count if i < 0 else i))

        var a = 0 if step > 0 else count - 1
        var b = count if step > 0 else -1
        if n[1].exists():
            a = bound(self.value(n[1]).number, 0, count) if step > 0 else bound(self.value(n[1]).number, -1, count - 1)
        if n[2].exists():
            b = bound(self.value(n[2]).number, 0, count) if step > 0 else bound(self.value(n[2]).number, -1, count - 1)
        var out = new_list()
        var text = String()
        for i in range(a, b, step):
            if v.kind == TEXT:
                text += all[i].text
            else:
                out.append(all[i].copy())
        return Value.of(text^) if v.kind == TEXT else out^

    def arguments(mut self, places: Value, names: Value) raises -> Arguments:
        var out = Arguments()
        for i in range(len(places)):
            out.list.append(self.value(places.items[][i]))
        for i in range(len(names)):
            out.named.put(names.items[][i].items[][1].text, self.value(names.items[][i].items[][2]))
        return out^

    def filter(mut self, node: Value, var v: Value) raises -> Value:
        ref n = node.items[]
        return filtered(n[2].text, v, self.arguments(n[3], n[4]))

    def call(mut self, node: Value) raises -> Value:
        ref n = node.items[]
        if n[4].exists() or n[5].exists():
            raise Error("the template calls a function with *, which is not known here")
        var given = self.arguments(n[2], n[3])
        if n[1].items[][0].text == "Name":
            ref name = n[1].items[][1].text
            var known = self.look_up(name)
            if known.kind == MACRO:
                return Value.of(self.macro(known[0], given))
            if known.kind != MISSING:
                raise Error("the template calls ", name, ", which is no function")
            if name == "namespace":
                return given.named.copy()
            if name == "raise_exception":
                raise Error(given.text(0, "message"))
            if name == "strftime_now":
                return Value.of(now(given.text(0, "form")))
            if name == "range":
                var a = given.get(0).number if len(given) > 1 else 0
                var b = given.get(1).number if len(given) > 1 else given.get(0).number
                var out = new_list()
                for i in range(a, b, given.get(2).number if len(given) > 2 else 1):
                    out.append(Value.of(i))
                return out^
            raise Error("the template calls ", name, ", which is not known here")
        var f = self.value(n[1])
        if f.kind == METHOD:
            return method(f.text, f[0], given)
        if f.kind == MACRO:
            return Value.of(self.macro(f[0], given))
        raise Error("the template calls something that is no function")

    def macro(mut self, tree: Value, given: Arguments) raises -> String:
        ref n = tree.items[]
        ref names = n[2]
        ref defaults = n[3]
        if len(given) > len(names):
            raise Error("the template gives ", n[1].text, " too much")
        var frame = new_object()
        for i in range(len(names)):
            var name = names[i][1].text
            var v = given.get(i, name)
            var d = i - (len(names) - len(defaults))
            if v.kind == MISSING and d >= 0 and i >= len(given) and name not in given.named:
                v = self.value(defaults[d])
            frame.put(name, v^)
        if len(self.frames) > 200:
            raise Error("the template calls itself without end")
        var before = self.base
        self.base = len(self.frames)
        self.frames.append(frame^)
        var out = String()
        _ = self.run(n[4], out)
        _ = self.frames.pop()
        self.base = before
        return out^


# What values can do


def bound_method(name: String, v: Value) -> Value:
    var m = Value(METHOD, 1, name)
    m.append(v.copy())
    return m^


def has_method(v: Value, name: String) -> Bool:
    if v.kind == OBJECT:
        return name in materialize[OF_OBJECT]()
    if v.kind == TEXT:
        return name in materialize[OF_TEXT]()
    return v.kind == LIST and name == "append"


def attribute(v: Value, name: String) raises -> Value:
    """v.name: as in jinja2 a function of the value comes before a key of the same name."""
    if v.kind == MISSING:
        raise Error("the template asks a missing value for its ", name)
    return bound_method(name, v) if has_method(v, name) else v.get(name)


def item(v: Value, key: Value) raises -> Value:
    """v[key]: here the key comes first."""
    if v.kind == MISSING:
        raise Error("the template looks into a missing value")
    if key.kind == TEXT:
        if key.text in v:
            return v.get(key.text)
        return bound_method(key.text, v) if has_method(v, key.text) else Value(MISSING)
    if key.kind == INT and (v.kind == LIST or v.kind == TEXT):
        var all = items_of(v)
        var i = key.number + len(all) if key.number < 0 else key.number
        return all[i].copy() if 0 <= i < len(all) else Value(MISSING)
    return Value(MISSING)


def compare(op: String, a: Value, b: Value) raises -> Bool:
    if op == "eq":
        return a == b
    if op == "ne":
        return a != b
    if op == "in":
        return contains(b, a)
    if op == "notin":
        return not contains(b, a)
    if op == "lt":
        return below(a, b)
    if op == "gt":
        return below(b, a)
    if op == "lteq":
        return not below(b, a)
    return not below(a, b)


def calculate(kind: String, a: Value, b: Value) raises -> Value:
    if kind == "Add" and a.kind == TEXT and b.kind == TEXT:
        return Value.of(a.text + b.text)
    if kind == "Add" and a.kind == LIST and b.kind == LIST:
        var out = a.own()
        for i in range(len(b)):
            out.append(b[i])
        return out^
    if a.kind not in (INT, BOOL) or b.kind not in (INT, BOOL):
        raise Error("the template calculates with things that do not go together")
    if kind == "Add":
        return Value.of(a.number + b.number)
    if kind == "Sub":
        return Value.of(a.number - b.number)
    if kind == "Mul":
        return Value.of(a.number * b.number)
    if b.number == 0:
        raise Error("the template divides by 0")
    return Value.of(a.number % b.number if kind == "Mod" else a.number // b.number)


def test(name: String, v: Value, given: Arguments) raises -> Bool:
    """{{ v is name }}"""
    if name == "defined":
        return v.kind != MISSING
    if name == "undefined":
        return v.kind == MISSING
    if name == "none":
        return v.kind == NONE
    if name == "string":
        return v.kind == TEXT
    if name == "mapping":
        return v.kind == OBJECT
    if name == "iterable" or name == "sequence":
        return v.kind in (TEXT, LIST, OBJECT, MISSING)
    if name == "boolean":
        return v.kind == BOOL
    if name == "true":
        return v.kind == BOOL and v.number == 1
    if name == "false":
        return v.kind == BOOL and v.number == 0
    if name == "number":
        return v.kind in (BOOL, INT, REAL)
    if name == "integer":
        return v.kind == INT
    if name == "float":
        return v.kind == REAL
    if name == "odd":
        return v.number % 2 == 1
    if name == "even":
        return v.number % 2 == 0
    if name in ("equalto", "eq", "sameas"):
        return v == given.get(0)
    if name == "in":
        return contains(given.get(0), v)
    raise Error("the template asks whether something is ", name, ", which is not known here")


def lowered(v: Value) -> Value:
    return Value.of(v.text.lower()) if v.kind == TEXT else v.copy()


def filtered(name: String, v: Value, given: Arguments) raises -> Value:
    """{{ v | name }}"""
    if name == "tojson":
        return Value.of(v.json())
    if name == "length" or name == "count":
        return Value.of(length(v))
    if name == "trim":
        return Value.of(strip(python_text(v), Optional(given.text(0, "chars")) if len(given) else Optional[String]()))
    if name == "string" or name == "safe":
        return Value.of(python_text(v))
    if name == "upper":
        return Value.of(python_text(v).upper())
    if name == "lower":
        return Value.of(python_text(v).lower())
    if name == "default" or name == "d":
        var also_empty = given.get(1, "boolean").true()
        return given.get(0, "default_value") if v.kind == MISSING or (also_empty and not v.true()) else v.copy()
    if name == "join":
        var by = python_text(given.get(0, "d"))
        var out = String()
        var all = items_of(v)
        for i in range(len(all)):
            out += (by if i else "") + python_text(all[i])
        return Value.of(out^)
    if name == "items":
        return pairs(v)
    if name == "list":
        return Value.of(items_of(v))
    if name == "first" or name == "last":
        var all = items_of(v)
        return all[0 if name == "first" else len(all) - 1].copy() if len(all) else Value(MISSING)
    if name == "replace":
        return Value.of(python_text(v).replace(given.text(0), given.text(1)))
    if name == "dictsort":
        var all = pairs(v).items[].copy()
        var out = List[Value]()
        for x in all:  # few enough to put each where it belongs
            var i = len(out)
            while i and below(lowered(x[0]), lowered(out[i - 1][0])):
                i -= 1
            out.insert(i, x.copy())
        return Value.of(out^)
    if name == "sort":
        var reverse = given.get(0, "reverse").true()
        var sensitive = given.get(1, "case_sensitive").true()
        var by = given.get(2, "attribute")
        var all = items_of(v)
        var out = List[Value]()
        for x in all:
            var k = item(x, by) if by.kind == TEXT else x.copy()
            if not sensitive:
                k = lowered(k)
            var i = len(out)
            while i:
                var other = item(out[i - 1], by) if by.kind == TEXT else out[i - 1].copy()
                if not sensitive:
                    other = lowered(other)
                if not (below(other, k) if reverse else below(k, other)):
                    break
                i -= 1
            out.insert(i, x.copy())
        return Value.of(out^)
    if name == "map":
        var out = new_list()
        for x in items_of(v):
            if "attribute" in given.named:
                out.append(item(x, given.named.get("attribute")))
            else:
                out.append(filtered(given.text(0), x, Arguments()))
        return out^
    raise Error("the template uses the filter ", name, ", which is not known here")


def method(name: String, v: Value, given: Arguments) raises -> Value:
    """v.name(...)"""
    if v.kind == OBJECT:
        if name == "items":
            return pairs(v)
        if name == "get":
            var found = v.get(given.text(0))
            if found.kind != MISSING:
                return found^
            return given.get(1) if len(given) > 1 else Value()
        if name == "keys":
            return Value.of(items_of(v))
        if name == "values":
            return Value.of(v.items[].copy())
    elif v.kind == LIST and name == "append":
        var shared = v.copy()
        shared.append(given.get(0))
        return Value()
    elif v.kind == TEXT:
        if name == "split" and len(given):
            var out = new_list()
            for part in split(v.text, given.text(0, "sep")):
                out.append(Value.of(part))
            return out^
        if name in ("strip", "lstrip", "rstrip"):
            var chars = Optional(given.text(0)) if len(given) else Optional[String]()
            return Value.of(strip(v.text, chars, left=name != "rstrip", right=name != "lstrip"))
        if name == "startswith":
            return Value.of(v.text.startswith(given.text(0)))
        if name == "endswith":
            return Value.of(v.text.endswith(given.text(0)))
        if name == "upper":
            return Value.of(v.text.upper())
        if name == "lower":
            return Value.of(v.text.lower())
        if name == "replace":
            return Value.of(v.text.replace(given.text(0), given.text(1)))
    raise Error("the template calls ", name, ", which is not known here")


def render(template: Value, variables: Value) raises -> String:
    var out = String()
    var r = Running(variables)
    _ = r.run(template[1], out)
    return out^
