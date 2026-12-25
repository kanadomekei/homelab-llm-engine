"""Writes which texts Python's forms accept, for test_forms.mojo to compare. Usage: form_cases.py OUT.json

tests/forms.py has checked those forms against another program's reading of the same schemas.
"""

import json
import random
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[2])
from engine.forms import OBJECT, Form, Schema

node = {"type": "object", "properties": {"v": {"type": "number"}, "next": {"type": "array", "items": {"$ref": "#/$defs/node"}}}, "required": ["v", "next"]}
tags = {"type": "array", "items": {"enum": ["a", "東", 'q"', 3]}, "minItems": 1, "maxItems": 3}
nick = {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}
person = {"name": {"type": "string", "minLength": 1, "maxLength": 12}, "age": {"type": "integer"}, "nick": nick, "tags": tags}
schemas = [
    None,
    {"type": "object", "properties": person, "required": ["name", "tags"], "additionalProperties": False},
    {"$defs": {"node": node}, "$ref": "#/$defs/node"},
    {"type": "object", "properties": {"kind": {"const": "x"}, "ok": {"type": ["boolean", "null"]}}, "additionalProperties": {"type": "integer"}},
    {"type": "array", "prefixItems": [{"type": "string"}, {"type": "boolean"}], "minItems": 2, "maxItems": 2},
    {"type": "object"},
    {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 4},
    {"allOf": [{"minLength": 2}]},
    True,
    {"type": "string", "pattern": "a+"},
    {"$ref": "#/nothing"},
    {"type": "object", "required": ["x"]},
    {"type": "what"},
    {"allOf": [{}, {}]},
    {"type": "array", "prefixItems": [{}], "items": {}},
    False,
]
values = [
    {"name": "Ann", "tags": ["a"]}, {"name": "東京😀", "age": -3, "nick": None, "tags": ["東", 'q"', 3]}, {"name": "", "tags": ["a"]}, {"name": "Ann", "tags": []},
    {"name": "Ann", "tags": ["a"] * 4}, {"name": "Ann", "age": 1.5, "tags": ["a"]}, {"name": "A name that is too long", "tags": ["a"]}, {"name": "Ann", "tags": ["a"], "more": 1},
    {"v": 1.5e-7, "next": [{"v": 0, "next": []}, {"v": -2, "next": [{"v": 3, "next": []}]}]}, {"v": 1, "next": [{"v": 0}]}, {"kind": "x", "ok": None, "other": 4}, {"kind": "y"},
    {"other": "text"}, {}, ["a", True], ["a"], ["a", True, 1], [], "text", None, [1, 2], [1, 2, 3, 4, 5], "\\u", 0,
]  # fmt: skip
broken = ['{"a": 01}', '{"a": 1,}', '{"a" 1}', '{"a": "\n"}', '{"a": tru}', '{"a": 1}}', '{"a": .5}', "{'a': 1}", "{", "{\n\n\n", '{"a": 1e5, "b": -0.5E-3}', '{"a": "\\u12G4"}']
luck, cases = random.Random(1), []


def wander(form):
    """A text that the form allows, by chance; brackets and quotes are likelier, so that it ends."""
    state, out = form.begin, bytearray()
    while not (() in state and (len(state) == 1 or luck.random() < 0.3)) and len(out) < 3000:
        nexts = sorted(set().union(*(stack[0].of for stack in state if stack)))
        closing = [b for b in nexts if b in b'"]}']
        out.append(luck.choice(closing if closing and luck.random() < 0.6 else nexts))
        state = form.after(state, out[-1:])
    return out


for schema in schemas:
    try:
        form = Form(OBJECT if schema is None else Schema(schema).form)
    except ValueError as problem:
        cases.append([schema, str(problem)])
        continue
    texts = [json.dumps(v, **how).encode() for v in values for how in ({}, {"indent": 2}, {"separators": (",", ":")}, {"ensure_ascii": False})]
    texts += [t.encode() for t in broken] + [wander(form) for _ in range(200)]
    for t in texts[-150:]:  # with one byte changed
        t = bytearray(t)
        t[luck.randrange(len(t))] = luck.randrange(256)
        texts.append(t)
    cases.append([schema, [[list(t), (s := form.after(form.begin, t)) is not None, s is not None and () in s] for t in texts]])
Path(sys.argv[1]).write_text(json.dumps(cases))
