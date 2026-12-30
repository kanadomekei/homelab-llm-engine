"""Turns a JSON schema into a grammar."""

from std.collections import Dict

from base.json import *
from text.grammar import ALWAYS, Grammar, NAMED, Part, in_order
from text.pattern import pattern
from text.ranges import Bounds, numbers, whole_numbers

# What would need a check that is not made here
comptime UNKNOWN = "multipleOf uniqueItems contains minProperties maxProperties patternProperties propertyNames dependentRequired dependentSchemas if then else not unevaluatedProperties unevaluatedItems"
comptime BOUNDS = "minimum maximum exclusiveMinimum exclusiveMaximum"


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
        if (s.kind == Kind.BOOL and s.true()) or (s.kind == Kind.OBJECT and len(s) == 0):
            return g.value
        if s.kind != Kind.OBJECT:
            raise Error("the schema ", s.json(), " cannot be used")
        for word in String(UNKNOWN).split(" "):
            if String(word) in s:
                raise Error("the schema's '", word, "' is not supported")
        for word in String(BOUNDS + " pattern").split(" "):
            for other in ["$ref", "const", "enum", "anyOf", "oneOf", "allOf"]:
                if String(word) in s and other in s:
                    raise Error("the schema's '", word, "' beside '", other, "' is not supported")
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
        if type.kind == Kind.TEXT:
            kinds.append(type.text)
        elif type.true():
            for x in type.items[]:
                kinds.append(x.text)
        else:
            for word in String(BOUNDS).split(" "):
                if String(word) in s and len(kinds) == 0:
                    kinds.append("number")
            if "minLength" in s or "maxLength" in s or "pattern" in s:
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
            var low, high = self.limits(s, "minItems", "maxItems")
            var first = s.get("prefixItems")
            if first.true():  # all of them, even where the schema would let the last ones go
                var n = len(first)
                var others = s.get("items")
                if (others.exists() and not (others.kind == Kind.BOOL and not others.true())) or n < low or (high != ALWAYS and n > high):
                    raise Error("the schema's 'prefixItems' with other items after them is not supported")
                var forms = List[Tuple[Int, Bool]]()
                for x in first.items[]:
                    forms.append((self.of(g, x), True))
                return g.inside("[", "]", in_order(g, forms, -1))
            var one = self.of(g, s.get("items") if "items" in s else Value.of(True))
            return g.inside("[", "]", g.listed(one, low, high))
        if kind == "string":
            if "pattern" in s:
                if "minLength" in s or "maxLength" in s:
                    raise Error("the schema's 'pattern' beside a length is not supported: say how often in the pattern")
                if s["pattern"].kind != Kind.TEXT:
                    raise Error("the schema's 'pattern' must be a text")
                return pattern(g, s["pattern"].text)
            var low, high = self.limits(s, "minLength", "maxLength")
            return g.quoted(low, high)
        if kind == "number" or kind == "integer":
            var bounds = self.bounds(s)
            if not bounds.low and not bounds.high:
                return g.number if kind == "number" else g.integer
            return numbers(g, bounds) if kind == "number" else whole_numbers(g, bounds)
        if kind == "null":
            return g.text("null")
        if kind == "boolean":
            return g.any([g.text("true"), g.text("false")])
        raise Error("the schema's type '", kind, "' is not known")

    def bounds(self, s: Value) raises -> Bounds:
        """What a number must lie between."""

        def bound(name: String) raises {imm} -> Optional[Int]:
            var v = s.get(name)
            if not v.exists():
                return None
            var whole = Int(v.as_float()) if v.kind == Kind.REAL and abs(v.as_float()) < 1e15 else v.number
            if (v.kind != Kind.INT and v.kind != Kind.REAL) or Float64(whole) != v.as_float() or abs(whole) > 1_000_000_000_000_000:
                raise Error("the schema's '", name, "' must be a whole number, and not a very large one")
            return whole

        var low = bound("minimum")
        var above = bound("exclusiveMinimum")
        var high = bound("maximum")
        var below = bound("exclusiveMaximum")
        var over = Bool(above) and (not low or above.value() >= low.value())
        var under = Bool(below) and (not high or below.value() <= high.value())
        return Bounds(above if over else low, below if under else high, over, under)

    def limits(self, s: Value, least: String, most: String) raises -> Tuple[Int, Int]:
        """How often something may come."""
        for name in [least, most]:
            var limit = s.get(name)
            if limit.exists() and (limit.kind != Kind.INT or limit.number < 0):
                raise Error("the schema's '", name, "' must be a whole number that is not negative")
        var low = s.get(least).number
        var high = s.get(most).number if s.get(most).exists() else ALWAYS
        if high != ALWAYS and low > high:
            raise Error("the schema's '", least, "' is more than its '", most, "'")
        return (low, high)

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
        if more.exists() and not (more.kind == Kind.BOOL and not more.true()):
            var form = self.of(g, more)
            others = g.every([g.string, g.colon, form])
        return g.inside("{", "}", in_order(g, pairs, others))
