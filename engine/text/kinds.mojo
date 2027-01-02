"""Which kinds of values a JSON schema lets through."""

from std.collections import Dict

from base.json import *

# A set of kinds is a number, with a bit for each
comptime NULL = 1
comptime YES_OR_NO = 2
comptime WHOLE = 4
comptime BROKEN = 8  # a number with a point or an exponent
comptime A_TEXT = 16
comptime A_LIST = 32
comptime AN_OBJECT = 64
comptime UNSAID = -1  # the schema says nothing about it: every kind, as all bits are set

comptime BOUNDS = "minimum maximum exclusiveMinimum exclusiveMaximum"


def kinds_named(type: String) -> Int:
    """What a schema's 'type' means; 0 if there is no such type."""
    if type == "number":
        return WHOLE | BROKEN
    for pair in [("null", NULL), ("boolean", YES_OR_NO), ("integer", WHOLE), ("string", A_TEXT), ("array", A_LIST), ("object", AN_OBJECT)]:
        if type == pair[0]:
            return pair[1]
    return 0


def kind_of(v: Value) -> Int:
    """A number is a whole one if it is written like one, however long it is."""
    if v.kind == Kind.REAL:
        return BROKEN if "." in v.text or "e" in v.text or "E" in v.text else WHOLE
    for pair in [(Kind.BOOL, YES_OR_NO), (Kind.INT, WHOLE), (Kind.TEXT, A_TEXT), (Kind.LIST, A_LIST), (Kind.OBJECT, AN_OBJECT)]:
        if v.kind == pair[0]:
            return pair[1]
    return NULL


def types_of(s: Value) raises -> List[String]:
    """What stands under 'type', if anything does."""
    var type = s.get("type")
    var out = List[String]()
    if not type.exists():
        return out^
    if type.kind == Kind.TEXT:
        out.append(type.text)
    elif type.kind == Kind.LIST:
        for x in type.items[]:
            if x.kind == Kind.TEXT:
                out.append(x.text)
    if len(out) == 0 or (type.kind == Kind.LIST and len(out) < len(type)):
        raise Error("the schema's 'type' must be a text or a list of texts")
    return out^


def meant_types(s: Value) -> List[String]:
    """The types that a schema without 'type' must mean, as its other words only make sense for these."""
    var out = List[String]()
    for word in String(BOUNDS).split(" "):
        if String(word) in s and len(out) == 0:
            out.append("number")
    if "minLength" in s or "maxLength" in s or "pattern" in s:
        out.append("string")
    if "items" in s or "prefixItems" in s or "minItems" in s or "maxItems" in s:
        out.append("array")
    if "properties" in s or "required" in s or "additionalProperties" in s:
        out.append("object")
    return out^


def found(whole: Value, name: String) -> Optional[Value]:
    """What a '$ref' with this name means."""
    var out = whole.copy()
    for part in name.removeprefix("#").split("/"):
        if not part:
            continue
        var key = String(part).replace("~1", "/").replace("~0", "~")
        if key not in out:
            return None
        out = out.get(key)
    return out^


struct Kinds(Movable):
    """Finds out which kinds of values a schema lets through. What makes no sense in the schema says nothing."""

    var whole: Value  # the schema that a '$ref' looks in
    var known: Dict[String, Int]  # of each '$ref'
    var texts: List[String]  # those that stand in an 'enum' or 'const' on the way

    def __init__(out self, whole: Value):
        self.whole = whole.copy()
        self.known = Dict[String, Int]()
        self.texts = List[String]()

    def of(mut self, s: Value, depth: Int = 0) -> Int:
        if s.kind != Kind.OBJECT or depth > 2 * DEEPEST:
            return UNSAID
        var out = UNSAID
        try:
            out = self.any_named(types_of(s))
        except:
            pass
        if "const" in s:
            out &= self.any_like([s.get("const")])
        if s.get("enum").kind == Kind.LIST:
            out &= self.any_like(s.get("enum").items[])
        for choice in ["anyOf", "oneOf"]:
            if s.get(choice).kind == Kind.LIST:
                var all = 0
                for x in s.get(choice).items[]:
                    all |= self.of(x, depth + 1)
                out &= all
        if s.get("allOf").kind == Kind.LIST:
            for x in s.get("allOf").items[]:
                out &= self.of(x, depth + 1)
        if s.get("$ref").kind == Kind.TEXT:
            var name = s.get("$ref").text
            if name not in self.known:
                self.known[name] = 0  # where it contains itself, that adds no other kind
                var meant = found(self.whole, name)
                self.known[name] = self.of(meant.value(), depth + 1) if meant else UNSAID
            out &= self.known.get(name, UNSAID)
        return out if out != UNSAID else self.any_named(meant_types(s))

    def any_named(self, types: List[String]) -> Int:
        var out = 0
        for type in types:
            out |= kinds_named(type)
        return out if len(types) else UNSAID

    def any_like(mut self, values: List[Value]) -> Int:
        var out = 0
        for v in values:
            out |= kind_of(v)
            if v.kind == Kind.TEXT:
                self.texts.append(v.text)
        return out
