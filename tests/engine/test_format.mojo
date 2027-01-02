"""Compares what is written in Mojo with what all three languages must mean (format/), where it is not made from there. Usage: test_format FORMAT_FOLDER."""

from std.sys import argv, exit

from base.json import *
from base.system import read_text
from front.service import ending, failure, message
from runtime.experts import Counters
from text.pieces import Says
from shared.cache_state import MAX_EXPERTS, PENDING, STATE_WIDTH
from shared.forms import KINDS, PACKED, bytes_of_16, form_of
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
    var read = agreed["kernel_forms"]
    for name in read.keys[]:
        say(read[name].number == bytes_of_16(name), "the kernels read " + name)
    say(len(read) == len(PACKED), "and no other form")
    var files = parse(read_text(folder + "/weights.json"))
    var packed = 0
    for name in files.keys[]:
        var said = files[name]
        if said.get("experts").kind == Kind.TEXT:  # the others are plain numbers, which the engine does not read
            var form = form_of(said["gguf"].number)
            var right = form.weights == said["weights"].number and form.bytes == said["bytes"].number
            say(right and String(form.read_as) == said["experts"].text, "GGUF's form " + name)
            packed += 1
    say(packed == KINDS, "and no other form")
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
