"""Compares what is written in Mojo with what all three languages must mean (format/), where it is not made from there. Usage: test_format FORMAT_FOLDER."""

from std.sys import argv, exit

from base.json import *
from base.system import read_text
from front.service import ending, failure, message
from shared import forms
from runtime.experts import Counters
from text.pieces import Says
from shared.agreed import bytes_of_16, form_of
from shared.cache_state import MAX_EXPERTS, PENDING, STATE_WIDTH
from text.families.known import family_of


def main() raises:
    var folder = String(argv()[1])
    var agreed = parse(read_text(folder + "/shared.json"))
    var wrong = 0

    def say(right: Bool, name: String) {mut wrong}:
        wrong += Int(not right)
        print("OK  " if right else "FAIL", name)

    def names(v: Value) -> List[String]:
        return [x.text for x in v.items[]]

    say(STATE_WIDTH == PENDING + MAX_EXPERTS, "the cache's state")
    for name in agreed["kernel_forms"].keys[]:
        say(forms.known_form(name), "the kernels read " + name)

    def size[name: StaticString]() {mut wrong}:
        var right = forms._packed(16, forms.FormOf[name].BITS) == bytes_of_16(name)
        wrong += Int(not right)
        print("OK  " if right else "FAIL", "the size of", name)

    size["q4_0"]()
    size["mxfp4"]()
    size["q4_k"]()
    size["nvfp4"]()
    size["q8_0"]()
    comptime for i in range(forms.KINDS):
        comptime B = forms.BlocksOf[i]
        var form = form_of(B.GGUF)
        say(form.weights == B.WEIGHTS and form.bytes == B.BYTES and bytes_of_16(form.read_as) == forms._packed(16, B.Packed.BITS), String("GGUF's form ", B.GGUF))
    for style in names(agreed["styles"]):
        _ = family_of(style)
    say(True, "families")

    # What we say must look like the examples, letter for letter but for how JSON writes letters
    var seen = 0
    for line in read_text(folder + "/lines.txt").split("\n"):
        if not line.startswith("< ") or line.startswith("< ready"):
            continue
        var words = line.split(" ", 3)
        var kind = String(words[2])
        var content = parse(String(words[3]))
        var made = content.copy()
        if kind == "end":
            made = ending(True, 30, 10, 4, 12.3, 9.0, Counters(100, 5))
        elif kind == "failed":
            made = failure(400, "too long", "context_length_exceeded")
        elif kind != "begin":
            say(kind in [String(x) for x in [Says.THINKING, Says.ANSWER, Says.CALL, Says.ARGUMENTS]], "a piece: " + kind)
        say(message(String(words[1]), kind, made) == String(line.removeprefix("< "), "\n"), String(line))
        seen += 1
    say(seen > 5, "examples")
    if wrong:
        exit(1)
