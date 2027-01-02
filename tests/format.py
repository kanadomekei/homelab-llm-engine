"""Checks that Python means what format/ says: how files are numbered, and how the engine that only pretends speaks.

Usage: pixi run test-format
"""

import contextlib
import io
import json
import re
import sys

from models.agreed import AGREED, ENGINE, in_mojo
from models.saving.sources import ROOT, model_sources, number_of, text_sources, what_matters
from tests.server import pretend_engine

failed = 0


def check(name, ok, seen=""):
    global failed
    failed += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {name}   {'' if ok else seen}")


for text, number in AGREED["numbers_of"].items():
    check(f"the number of {text!r}", number_of(text.encode()) == number, number_of(text.encode()))
for file, text in in_mojo().items():
    check(f"what Mojo is told in {file.relative_to(ROOT)}", file.read_text() == text, "pixi run agree")
code = AGREED["code"]
operations = {
    name for p in ROOT.glob("kernels/**/*.mojo") for name in re.findall(r'register\("(.*?)"\)', p.read_text())
}
used = [
    p
    for p in model_sources(operations) | text_sources()
    if f'"{ENGINE["settings"][-1]}"' in (ROOT / p).read_text()
]
check("another setting of the engine makes no prepared model old", operations and not used, used)
check("what matters in a program", what_matters(code["text"].encode()) == code["matters"].encode())

lines = (ROOT / "format/lines.txt").read_text().splitlines()
examples = {}
for line in lines:
    way, first, *rest = line.split(" ", 3)
    if way == "<" and first != "ready":
        examples[rest[0]] = json.loads(rest[1])
messages = json.dumps([{"role": "user", "content": "think"}])
fail = json.dumps([{"role": "user", "content": "too long"}])
said = io.StringIO()
with contextlib.redirect_stdout(said):
    for prompt in messages, fail:
        pretend_engine.answer("7", {"prompt": prompt, "least": 1, "thought": None})
for line in {line.split(" ")[1]: line for line in said.getvalue().splitlines()}.values():
    _, kind, content = line.split(" ", 2)
    content, example = json.loads(content), examples[kind]
    same = type(content) is type(example) and (not isinstance(content, dict) or [*content] == [*example])
    check(f"the pretending engine says '{kind}' as the real one", same, (content, example))
print("FAIL" if failed else "OK")
sys.exit(bool(failed))
