"""Compares which texts fit a form with recorded cases. Usage: test_forms CASES.json.

The cases come from the forms that the engine had in Python (commit 0919d65), which had been checked against the library jsonschema.
Ranges and patterns are from tools/new_model/make_form_cases.py. The last ones are schemas as Pydantic and OpenAI's library write them, and ones
that make no sense or ask for what is not checked.
"""

from std.sys import argv, exit

from text.forms import *
from base.system import read_text


def main() raises:
    var cases = parse(read_text(String(argv()[1])))
    var wrong = 0
    for i in range(len(cases)):
        var schema = cases[i][0]
        var name = String(schema.json()[byte=0 : min(70, schema.json().byte_length())])
        var form: TextForm
        try:
            form = TextForm(schema.copy() if schema.exists() else Value(Kind.MISSING))
        except e:
            var ok = cases[i][1].kind == Kind.TEXT and cases[i][1].text == String(e)
            wrong += Int(not ok)
            print("OK  " if ok else "FAIL", name, "refused:", e)
            continue
        if cases[i][1].kind == Kind.TEXT:
            print("FAIL", name, "should be refused:", cases[i][1].text)
            wrong += 1
            continue
        var texts = cases[i][1]
        var bad = 0
        for k in range(len(texts)):
            var bytes = List[UInt8]()
            for b in texts[k][0].items[]:
                bytes.append(UInt8(b.number))
            var state = form.after(form.state, bytes)
            var may_end = state != NOWHERE and END in form.states[state]
            if (state != NOWHERE) != texts[k][1].true() or may_end != texts[k][2].true():
                bad += 1
                if bad < 3:
                    print("  ", readable(bytes))
        wrong += bad
        print("OK  " if bad == 0 else "FAIL", name, "-", len(texts) - bad, "of", len(texts), "texts,", len(form.states), "states")
    if wrong:
        exit(1)
