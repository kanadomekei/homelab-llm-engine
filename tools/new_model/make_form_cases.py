"""Adds cases for number ranges and patterns to tests/cases/forms.json, where test_forms compares them with the engine.

Usage: python tools/new_model/make_form_cases.py    (only after a change here)

What is right comes from Python's own json and re: every short text out of a few letters is tried. A text may go on if it begins one of the
texts that fit, of up to MORE letters more.
"""

import json
import re
from itertools import product
from pathlib import Path

CASES = Path(__file__).resolve().parents[2] / "tests/cases/forms.json"
MORE = 3
RANGES = [
    ({"type": "integer", "minimum": 7, "maximum": 131}, "0179-", 3),
    ({"type": "integer", "minimum": -12, "maximum": 3}, "0123-", 3),
    ({"type": "integer", "exclusiveMinimum": 9}, "0189-", 3),
    ({"type": "integer", "exclusiveMaximum": -9}, "0189-", 3),
    ({"type": "integer", "minimum": 0}, "019-", 3),
    ({"type": "integer", "minimum": 199, "maximum": 1000}, "0129", 4),
    ({"type": "integer", "minimum": 5, "maximum": 5}, "056-", 3),
    ({"type": "number", "minimum": 0, "maximum": 1}, "0159.-", 4),
    ({"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1}, "019.-", 4),
    ({"type": "number", "minimum": -1, "exclusiveMaximum": 10}, "019.-", 4),
    ({"type": "number", "exclusiveMinimum": -2, "maximum": -1}, "0129.-", 4),
    ({"minimum": 3.0}, "0239.-", 4),
    ({"type": "number", "maximum": 0}, "019.-", 4),
]
PATTERNS = [
    ("a+", "ab", 4),
    ("^a+$", "ab", 4),
    ("^(ab|b)*c?$", "abc", 4),
    ("^[a-c]{2,3}$", "abcd", 4),
    ("^[^ab]b?$", "abc", 3),
    (r"^\d{2}-\d$", "12-", 4),
    (r"^(?:\w|-)+$", "a-_ ", 3),
    (r"b\sa$|^c", "abc ", 4),
    ("^あ[い-え]$", "あうお", 3),
    ("^[^a]é?.$", "aé日", 3),
    ("^(a*)*b{2}$", "ab", 4),
    ("^a.?b$", "ab€", 3),
    ("", "ab", 2),
]
WRONG = [
    (
        {"type": "string", "pattern": "a(?=b)"},
        "the schema's 'pattern' cannot be used: looking ahead is not supported",
    ),
    ({"type": "string", "pattern": "(a"}, "the schema's 'pattern' cannot be used: a '(' without its ')'"),
    ({"type": "string", "pattern": "a)"}, "the schema's 'pattern' cannot be used: a ')' without its '('"),
    (
        {"type": "string", "pattern": r"(a)\1"},
        "the schema's 'pattern' cannot be used: '\\1' is not supported",
    ),
    ({"type": "integer", "minimum": 5, "maximum": 4}, "no answer can fit the schema"),
    ({"type": "number", "exclusiveMinimum": 5, "maximum": 5}, "no answer can fit the schema"),
    (
        {"type": "number", "minimum": 0.5},
        "the schema's 'minimum' must be a whole number, and not a very large one",
    ),
    (
        {"type": "string", "pattern": "a", "maxLength": 3},
        "the schema's 'pattern' beside a length is not supported: say how often in the pattern",
    ),
    ({"enum": [1, 2], "minimum": 2}, "the schema's 'minimum' beside 'enum' is not supported"),
    ({"type": "integer", "multipleOf": 2}, "the schema's 'multipleOf' is not supported"),
]


def is_number(schema, text):
    """Without an exponent, and 0 without a sign, as our numbers are written."""
    whole = schema.get("type") == "integer"
    if not re.fullmatch(r"-?(0|[1-9]\d*)" + ("" if whole else r"(\.\d+)?"), text):
        return False
    x = float(text)
    return (
        not (x == 0 and text[0] == "-")
        and schema.get("minimum", x) <= x <= schema.get("maximum", x)
        and schema.get("exclusiveMinimum", x - 1) < x < schema.get("exclusiveMaximum", x + 1)
    )


def texts(letters, length):
    return ("".join(t) for n in range(length + 1) for t in product(letters, repeat=n))


def case(schema, letters, length, fits, mark=""):
    """`mark`: what stands around a text."""
    begins = {mark}
    for t in texts(letters, length + MORE):
        if fits(t):
            whole = mark + t + mark
            begins.update(whole[:n] for n in range(len(whole) + 1))
    out = []
    for t in texts(letters, length):
        for text, whole in ((mark + t, not mark), (mark + t + mark, True)) if mark else ((t, True),):
            out.append([list(text.encode()), text in begins, whole and fits(t)])
    return [schema, out]


def main():
    old = [c for c in json.loads(CASES.read_text()) if not is_ours(c[0])]
    new = [case(s, letters, n, lambda t, s=s: is_number(s, t)) for s, letters, n in RANGES]
    for p, letters, n in PATTERNS:
        fits = lambda t, p=re.compile(p, re.A): p.search(t) is not None
        new.append(case({"type": "string", "pattern": p}, letters, n, fits, '"'))
    new += [[schema, why] for schema, why in WRONG]
    CASES.write_text(json.dumps(old + new, ensure_ascii=False))
    print(len(old), "cases stay,", len(new), "are new")


def is_ours(schema):
    words = {"pattern", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}
    return isinstance(schema, dict) and bool(words & schema.keys())


if __name__ == "__main__":
    main()
