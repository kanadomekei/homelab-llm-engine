"""Holds an answer to a form: any JSON object, or one that fits a JSON schema.

A form is a grammar over bytes, made of the small pieces below. While the model writes, `Form` knows everything that may come next, and
`Formed` picks the likeliest token that fits it. So the answer can always be read by a program, whatever the model would rather say.
"""

import json

import numpy as np


class Unknown(ValueError):
    """The schema asks for something that is not checked here. Better to say so than to give an answer that may break it."""


class One:
    """One byte out of `of`."""

    def __init__(self, of):
        self.of = frozenset(of)


class All:
    def __init__(self, *parts):
        self.parts = parts


class Any:
    def __init__(self, *options):
        self.options = options


class Times:
    """`of`, `low` to `high` times; without `high`, as often as it likes. `of` must not be empty."""

    def __init__(self, of, low=0, high=None):
        self.of, self.low, self.high = of, low, high
        self.less = None  # the same after one of them

    def after_one(self):
        if self.low == 0 and self.high is None:
            return self
        if not self.less:
            self.less = Times(self.of, max(self.low - 1, 0), None if self.high is None else self.high - 1)
        return self.less


class Named:
    """What stands under this name, so that a form can contain itself."""

    def __init__(self, names, name):
        self.names, self.name = names, name


def text(s):
    return All(*(One([b]) for b in s.encode()))


def span(first, last):
    return range(first, last + 1)


NOTHING = All()
MORE = One(span(0x80, 0xBF))  # UTF-8: the bytes after a character's first
DIGIT = One(b"0123456789")
HEX = One(b"0123456789abcdefABCDEF")
CHARACTER = Any(
    One(set(span(0x20, 0x7F)) - set(b'"\\')),
    All(One(span(0xC2, 0xDF)), MORE),
    All(One([0xE0]), One(span(0xA0, 0xBF)), MORE),
    All(One([*span(0xE1, 0xEC), 0xEE, 0xEF]), MORE, MORE),
    All(One([0xED]), One(span(0x80, 0x9F)), MORE),
    All(One([0xF0]), One(span(0x90, 0xBF)), MORE, MORE),
    All(One(span(0xF1, 0xF3)), MORE, MORE, MORE),
    All(One([0xF4]), One(span(0x80, 0x8F)), MORE, MORE),
    All(text("\\"), One(b'"\\/bfnrt')),
    All(text("\\u"), HEX, HEX, HEX, HEX),
)
INTEGER = All(Any(NOTHING, text("-")), Any(text("0"), All(One(b"123456789"), Times(DIGIT))))
EXPONENT = All(One(b"eE"), Any(NOTHING, One(b"+-")), Times(DIGIT, 1))
NUMBER = All(INTEGER, Any(NOTHING, All(text("."), Times(DIGIT, 1))), Any(NOTHING, EXPONENT))
SPACE = Any(
    NOTHING, text(" "), All(text("\n"), Times(text(" "), 0, 40))
)  # not without end, or a model may never stop
COLON = All(text(":"), SPACE)
COMMA = All(text(","), SPACE)


def quoted(low=0, high=None):
    return All(text('"'), Times(CHARACTER, low, high), text('"'))


STRING = quoted()


def inside(open, close, content):
    return All(text(open), SPACE, content, SPACE, text(close))


def listed(item, low=0, high=None):
    """`low` to `high` of them, with commas between."""
    if high is not None and (high < low or high == 0):
        return NOTHING
    some = All(item, Times(All(COMMA, item), max(low - 1, 0), None if high is None else high - 1))
    return some if low else Any(NOTHING, some)


def anything():
    """Any JSON value, and any JSON object."""
    names = {}
    value = Named(names, "value")
    obj = inside("{", "}", listed(All(STRING, COLON, value)))
    names["value"] = Any(
        obj, inside("[", "]", listed(value)), STRING, NUMBER, *map(text, ("true", "false", "null"))
    )
    return value, obj


VALUE, OBJECT = anything()


class Schema:
    """A JSON schema as a form: `Schema(schema).form`. An object's parts come in the schema's order."""

    # what would need a check that is not made here
    UNKNOWN = """pattern minimum maximum exclusiveMinimum exclusiveMaximum multipleOf uniqueItems contains minProperties maxProperties
    patternProperties propertyNames dependentRequired dependentSchemas if then else not unevaluatedProperties unevaluatedItems""".split()
    OF_TYPE = {
        "string": ("minLength", "maxLength"),
        "array": ("items", "prefixItems", "minItems", "maxItems"),
        "object": ("properties", "required", "additionalProperties"),
    }

    def __init__(self, schema):
        self.whole, self.names = schema, {}
        self.form = self.of(schema)

    def of(self, s):
        if s is True or s == {}:
            return VALUE
        if not isinstance(s, dict):
            raise Unknown(f"the schema {json.dumps(s)[:80]} cannot be used")
        if unknown := [k for k in self.UNKNOWN if k in s]:
            raise Unknown(f"the schema's {unknown[0]!r} is not supported")
        if "$ref" in s:
            return self.named(s["$ref"])
        if "const" in s:
            return self.constant(s["const"])
        if "enum" in s:
            return Any(*map(self.constant, s["enum"]))
        for choice in ("anyOf", "oneOf", "allOf"):
            if choice in s:
                if choice == "allOf" and len(s[choice]) > 1:
                    raise Unknown("the schema's 'allOf' with more than one part is not supported")
                return Any(*map(self.of, s[choice]))
        kinds = s.get("type") or [kind for kind, words in self.OF_TYPE.items() if any(w in s for w in words)]
        if not kinds:
            return VALUE
        return Any(*(self.typed(kind, s) for kind in ([kinds] if isinstance(kinds, str) else kinds)))

    def constant(self, value):
        return text(json.dumps(value, ensure_ascii=False))

    def named(self, name):
        if name not in self.names:
            self.names[name] = None  # it may contain itself
            found = self.whole
            try:
                for part in name.removeprefix("#").strip("/").split("/") if name != "#" else ():
                    found = found[part.replace("~1", "/").replace("~0", "~")]
            except (KeyError, TypeError):
                raise Unknown(f"the schema has no {name!r}") from None
            self.names[name] = self.of(found)
        return Named(self.names, name)

    def typed(self, kind, s):
        if kind == "object":
            return self.object(s)
        if kind == "array":
            low, high = s.get("minItems", 0), s.get("maxItems")
            if first := s.get("prefixItems"):  # all of them, even where the schema would let the last ones go
                if s.get("items") not in (None, False) or not low <= len(first) <= (high or len(first)):
                    raise Unknown("the schema's 'prefixItems' with other items after them is not supported")
                return inside("[", "]", self.in_order([(self.of(x), True) for x in first]))
            return inside("[", "]", listed(self.of(s.get("items", True)), low, high))
        if kind == "string":
            return quoted(s.get("minLength", 0), s.get("maxLength"))
        simple = {"number": NUMBER, "integer": INTEGER, "null": text("null")}
        simple["boolean"] = Any(text("true"), text("false"))
        if kind not in simple:
            raise Unknown(f"the schema's type {kind!r} is not known")
        return simple[kind]

    def object(self, s):
        parts, must, more = s.get("properties") or {}, s.get("required") or [], s.get("additionalProperties")
        if missing := [name for name in must if name not in parts]:
            raise Unknown(f"the schema requires {missing[0]!r} without describing it")
        if not parts and more is None:
            return OBJECT
        pairs = [
            (All(self.constant(name), COLON, self.of(what)), name in must) for name, what in parts.items()
        ]
        others = All(STRING, COLON, self.of(more)) if more else None
        return inside("{", "}", self.in_order(pairs, others))

    def in_order(self, items, others=None):
        """`items`: [(form, whether it must be there)...], then any number of `others`; with commas between."""
        # built from the last to the first: what may follow if something came before, and if nothing did
        after = Times(All(COMMA, others)) if others else NOTHING
        begin = listed(others) if others else NOTHING
        for form, must in reversed(items):
            here, first = All(COMMA, form, after), All(form, after)
            after, begin = (here, first) if must else (Any(here, after), Any(first, begin))
        return begin


class Form:
    """Everything that may come next in a grammar. A state is a set of stacks: what is still to be written, nearest first."""

    def __init__(self, grammar):
        self.known = {}
        self.begin = self.spread([(grammar, ())])

    def spread(self, stacks):
        """Opens what lies on top until every stack begins with a byte, or is empty: then the answer may end here."""
        out, seen, todo = set(), set(), list(stacks)
        while todo:
            stack = todo.pop()
            if stack in seen:
                continue
            seen.add(stack)
            if not stack or isinstance(stack[0], One):
                out.add(stack)
                continue
            top, rest = stack
            if isinstance(top, All):
                for part in reversed(top.parts):
                    rest = part, rest
                todo.append(rest)
            elif isinstance(top, Any):
                todo += ((option, rest) for option in top.options)
            elif isinstance(top, Named):
                todo.append((top.names[top.name], rest))
            else:
                if top.low == 0:
                    todo.append(rest)
                if top.high != 0:
                    todo.append((top.of, (top.after_one(), rest)))
        return frozenset(out)

    def after(self, state, written):
        """The state after these bytes, or None if they do not fit."""
        for byte in written:
            key = state, byte
            if key not in self.known:
                if len(self.known) > 200_000:
                    self.known.clear()
                rests = [stack[1] for stack in state if stack and byte in stack[0].of]
                self.known[key] = self.spread(rests) if rests else None
            state = self.known[key]
            if state is None:
                return None
        return state


class Formed:
    """Picks tokens like `choose`, but in the answer only those that fit the form. `reader` says what is being written.

    `thought` and `call`: the marks that may come instead of the answer's beginning, if there are any.
    """

    def __init__(self, form, tok, reader, choose=None, thought=None, call=None):
        self.form, self.tok, self.reader, self.choose, self.marks = form, tok, reader, choose, (thought, call)
        self.state, self.begun, self.called = form.begin, False, False

    def fits(self, token):
        """The state after this token, True for one that is no text, or None."""
        if token in self.tok.answer_ends:
            return True if () in self.state else None
        written = self.tok.bytes_of(token)
        if written is None:
            return True if token in self.marks and not self.begun else None
        return self.form.after(self.state, written) if written else None

    def __call__(self, logits):
        if self.called or not self.reader.answering:
            if not self.called and not self.begun:  # no end without an answer
                logits = logits.copy()
                logits[list(self.tok.answer_ends)] = -np.inf
            return self.choose(logits) if self.choose else int(logits.argmax())
        for n in (16, 1024, len(logits)):  # nearly always one of the first few fits
            likeliest = np.argpartition(-logits, n - 1)[:n]
            likeliest = likeliest[np.argsort(-logits[likeliest])].tolist()
            fitting = {}
            for token in likeliest:
                if (state := self.fits(token)) is not None:
                    fitting[token] = state
                    if not self.choose:
                        break
            if fitting:
                break
        else:
            raise RuntimeError("no token fits the form")
        token = next(iter(fitting))
        if self.choose and len(fitting) > 1:
            left = np.full_like(logits, -np.inf)
            left[list(fitting)] = logits[list(fitting)]
            token = self.choose(left)
        if fitting[token] is not True:
            self.state, self.begun = fitting[token], True
        self.called = token == self.marks[1]  # a call has a form of its own
        return token
