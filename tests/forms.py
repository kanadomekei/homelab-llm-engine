"""Checks the forms an answer can be held to (engine/forms.py) against another program's reading of the same schemas. Needs no GPU.

Usage: uvx --with numpy --with jsonschema python tests/forms.py
"""

import json
import random
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
from jsonschema import Draft202012Validator

from engine.forms import OBJECT, Form, Schema, Unknown

PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 12},
        "age": {"type": "integer"},
        "nick": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        "tags": {"type": "array", "items": {"enum": ["a", "東", 'q"', 3]}, "minItems": 1, "maxItems": 3},
    },
    "required": ["name", "tags"],
    "additionalProperties": False,
}
TREE = {
    "$defs": {
        "node": {
            "type": "object",
            "properties": {
                "v": {"type": "number"},
                "next": {"type": "array", "items": {"$ref": "#/$defs/node"}},
            },
            "required": ["v", "next"],
        }
    },
    "$ref": "#/$defs/node",
}
MIXED = {
    "type": "object",
    "properties": {"kind": {"const": "x"}, "ok": {"type": ["boolean", "null"]}},
    "additionalProperties": {"type": "integer"},
}
PAIR = {
    "type": "array",
    "prefixItems": [{"type": "string"}, {"type": "boolean"}],
    "minItems": 2,
    "maxItems": 2,
}
ANY = {"type": "object"}
SCHEMAS = {"person": PERSON, "tree": TREE, "mixed": MIXED, "pair": PAIR, "any": ANY}
VALUES = [
    {"name": "Ann", "tags": ["a"]},
    {"name": "東京😀", "age": -3, "nick": None, "tags": ["東", 'q"', 3]},
    {"name": "", "tags": ["a"]},
    {"name": "Ann", "tags": []},
    {"name": "Ann", "tags": ["a", "a", "a", "a"]},
    {"name": "Ann", "tags": ["b"]},
    {"name": "Ann", "age": 1.5, "tags": ["a"]},
    {"name": "Ann"},
    {"name": "A name that is too long", "tags": ["a"]},
    {"name": "Ann", "tags": ["a"], "more": 1},
    {"v": 1.5e-7, "next": [{"v": 0, "next": []}, {"v": -2, "next": [{"v": 3, "next": []}]}]},
    {"v": 1, "next": [{"v": 0}]},
    {"kind": "x", "ok": None, "other": 4},
    {"kind": "y"},
    {"other": "text"},
    {},
    ["a", True],
    ["a"],
    ["a", True, 1],
    [],
    "text",
    None,
]
failed = 0


def check(name, ok, seen=""):
    global failed
    failed += not ok
    print("OK  " if ok else "FAIL", name, "" if ok else repr(seen)[:300], flush=True)


def accepts(form, text):
    state = form.after(form.begin, text.encode())
    return state is not None and () in state


def wander(form, luck):
    """A text that the form allows, by chance; brackets and quotes are likelier, so that it ends."""
    state, out = form.begin, bytearray()
    while not (() in state and (len(state) == 1 or luck.random() < 0.3)):
        nexts = sorted(set().union(*(stack[0].of for stack in state if stack)))
        closing = [b for b in nexts if b in b'"]}']
        byte = luck.choice(closing if closing and luck.random() < 0.6 else nexts)
        out.append(byte)
        state = form.after(state, [byte])
    return out.decode()


for name, schema in SCHEMAS.items():
    form, right = Form(Schema(schema).form), Draft202012Validator(schema).is_valid
    wrong = []
    for value in VALUES:
        for style in ({}, {"indent": 2}, {"separators": (",", ":")}, {"ensure_ascii": False}):
            escaped = "\\u" in json.dumps(value) and "ensure_ascii" not in style
            if escaped and name == "person":  # the words of a list must be written as they are
                continue
            text = json.dumps(value, **style)
            if accepts(form, text) != right(value):
                wrong.append((text, right(value)))
    check(f"{name}: {len(VALUES)} values in four ways", not wrong, wrong)
    luck, wrong = random.Random(1), []
    for _ in range(300):
        text = wander(form, luck)
        if not right(json.loads(text)):
            wrong.append(text)
    check(f"{name}: 300 texts by chance", not wrong, wrong)

form = Form(OBJECT)
for text in (
    '{"a": 01}',
    '{"a": 1,}',
    '{"a" 1}',
    '{"a": "\n"}',
    '{"a": tru}',
    '{"a": 1}}',
    '{"a": .5}',
    "{'a': 1}",
    "[1]",
    "{",
):
    check(f"refused: {text!r}", not accepts(form, text))
check("half a character refused", form.after(form.begin, '{"東'.encode()[:-1] + b'"') is None)
check("no end of empty lines", form.after(form.begin, b"{\n\n\n") is None)
for schema in (
    {"type": "string", "pattern": "a+"},
    {"$ref": "#/nothing"},
    {"type": "color"},
    {"properties": {"a": {}}, "required": ["b"]},
):
    try:
        Schema(schema)
        check(f"refused: {schema}", False, "accepted")
    except Unknown as problem:
        check(f"refused: {problem}", True)
print("FAIL" if failed else "OK")
sys.exit(failed > 0)
