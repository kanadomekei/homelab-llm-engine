"""Turns a JSON schema into a grammar."""

from std.collections import Dict

from base.json import *
from text.grammar import ALWAYS, Grammar, Part, PartKind, in_order
from text.kinds import *
from text.pattern import pattern
from text.ranges import Bounds, numbers, whole_numbers

# What would need a check that is not made here
comptime UNKNOWN = "multipleOf uniqueItems contains minProperties maxProperties patternProperties propertyNames dependentRequired dependentSchemas if then else not unevaluatedProperties unevaluatedItems"
# These say by themselves what a value is. Beside them no other condition is checked but 'type'
comptime CHOICES = "$ref const enum anyOf oneOf allOf"
comptime CONDITIONS = BOUNDS + " pattern minLength maxLength items prefixItems minItems maxItems properties required additionalProperties"
comptime LARGEST = 1_000_000_000_000_000  # bound of a number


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
        var types = types_of(s)
        var choices = [String(word) for word in String(CHOICES).split(" ") if String(word) in s]
        if len(choices):
            return self.chosen(g, s, choices, types)
        if len(types) == 0:
            types = meant_types(s)
        if len(types) == 0:
            return g.value
        var all = List[Int]()
        for type in types:
            all.append(self.typed(g, type, s))
        return g.any(all^)

    def chosen(mut self, mut g: Grammar, s: Value, choices: List[String], types: List[String]) raises -> Int:
        """What `choices` say, of these types if there are any."""
        var choice = choices[0]
        if len(choices) > 1 and choices != ["const", "enum"]:  # some programs write both of these
            raise Error("the schema's '", choice, "' beside '", choices[len(choices) - 1], "' is not supported")
        for word in String(CONDITIONS).split(" "):
            if String(word) in s and not asks_nothing(String(word), s[String(word)]):
                raise Error("the schema's '", word, "' beside '", choice, "' is not supported")
        var kinds = 0 if len(types) else UNSAID
        for type in types:
            if not kinds_named(type):
                raise Error("the schema's type '", type, "' is not known")
            kinds |= kinds_named(type)
        if choice == "const" or choice == "enum":
            var values = part(s, "enum", Kind.LIST, "a list").items[].copy() if "enum" in s else [s["const"]]
            var all = List[Int]()
            for v in values:
                var fits = kinds & kind_of(v) != 0
                if not fits and kinds & WHOLE and v.kind == Kind.REAL:  # 3.0 is an integer too
                    fits = v.as_float() == round(v.as_float())
                if fits and ("const" not in s or v == s["const"]):
                    all.append(g.text(v.json()))
            if len(values) and len(all) == 0:
                raise Error("no value of the schema's '", choice, "' fits what stands beside it")
            return g.any(all^)
        var made: Int
        if choice == "$ref":
            if s["$ref"].kind != Kind.TEXT:
                raise Error("the schema's '$ref' must be a text")
            made = self.named(g, s["$ref"].text)
        else:
            var options = part(s, choice, Kind.LIST, "a list")
            if choice == "allOf" and len(options) > 1:
                raise Error("the schema's 'allOf' with more than one part is not supported")
            var all = List[Int]()
            for x in options.items[]:
                all.append(self.of(g, x))
            made = g.any(all^)
        if kinds != UNSAID:
            var only = new_object()  # without the type
            only.put(choice, s[choice])
            var all = Kinds(self.whole)
            if all.of(only) & ~kinds:
                raise Error("the schema's 'type' beside '", choice, "' is not supported, unless all its parts are of this type")
        return made

    def named(mut self, mut g: Grammar, name: String) raises -> Int:
        if name not in self.names:
            var here = g.add(Part(PartKind.named, [g.nothing]))  # known before it is made, as it may contain itself
            self.names[name] = here
            var meant = found(self.whole, name)
            if not meant:
                raise Error("the schema has no '", name, "'")
            var made = self.of(g, meant.value())
            g.all[here].parts[0] = made
        return self.names[name]

    def typed(mut self, mut g: Grammar, kind: String, s: Value) raises -> Int:
        if kind == "object":
            return self.object(g, s)
        if kind == "array":
            var low, high = self.limits(s, "minItems", "maxItems")
            var first = part(s, "prefixItems", Kind.LIST, "a list")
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
            if (v.kind != Kind.INT and v.kind != Kind.REAL) or Float64(whole) != v.as_float() or not -LARGEST <= whole <= LARGEST:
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
        var parts = part(s, "properties", Kind.OBJECT, "an object")
        var must = part(s, "required", Kind.LIST, "a list of texts")
        var more = s.get("additionalProperties")
        var names = List[String]()
        for m in must.items[]:
            if m.kind != Kind.TEXT:
                raise Error("the schema's 'required' must be a list of texts")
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


def part(s: Value, name: String, kind: Kind, what: String) raises -> Value:
    """What stands there, if anything does, and if it is of this kind."""
    var v = s.get(name)
    if kind == Kind.OBJECT and v.kind == Kind.LIST and len(v) == 0:
        return new_object()  # as PHP writes an empty object
    if v.exists() and v.kind != kind:
        raise Error("the schema's '", name, "' must be ", what)
    return v^


def asks_nothing(word: String, v: Value) -> Bool:
    """Whether this condition lets everything through, as programs write some of them always."""
    if v.kind == Kind.INT:
        return v.number == 0 and (word == "minLength" or word == "minItems")
    return not v.exists() or (v.kind == Kind.BOOL and v.true()) or (v.kind.holds() and len(v) == 0)
