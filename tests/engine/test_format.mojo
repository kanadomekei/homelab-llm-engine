"""Compares what is written in Mojo with what all three languages must mean (format/). Usage: test_format FORMAT_FOLDER."""

from std.sys import argv, exit

from base.json import *
from base.system import read_text
from front.arguments import KNOWN
from front.service import KINDS, ending, failure, message
from kernels.attention import delta
from kernels.products import numbers, weights
from kernels.experts.state import STATE_WIDTH
from memory import layers
from runtime import weights as files
from runtime.experts import Counters
from runtime.prepared import VERSION, hash_of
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

    say(agreed["prepared"].number == VERSION, "the version of prepared models")
    say(names(agreed["engine_settings"]) == [String(x) for x in materialize[KNOWN]()], "settings")
    say(names(agreed["memories"]) == [String(layers.ALL), String(layers.WINDOW), String(layers.FIXED)], "kinds of memories")
    say(names(agreed["activations"]).index("silu") == numbers.SILU and names(agreed["activations"]).index("gelu") == numbers.GELU and names(agreed["activations"]).index("clamped") == numbers.CLAMPED and names(agreed["activations"]).index("situ") == numbers.SITU, "activations")
    say(names(agreed["weights"]).index("q4_0") == weights.Q4_0 and names(agreed["weights"]).index("mxfp4") == weights.MXFP4 and names(agreed["weights"]).index("q4_k") == weights.Q4_K and names(agreed["weights"]).index("nvfp4") == weights.NVFP4 and names(agreed["weights"]).index("q8_0") == weights.Q8_0, "forms of weights")
    var forms = parse(read_text(folder + "/weights.json"))
    for name in forms.keys[]:
        ref form = forms[name]
        if "experts" not in form:  # plain numbers, which the engine does not read
            continue
        var kind = form["gguf"].number
        var sizes = files.block(kind)
        say(sizes[0] == form["weights"].number and sizes[1] == form["bytes"].number and files.expert_form(kind) == form["experts"].text, "weights in " + name)
        say(form["experts"].text in names(agreed["weights"]), "the kernels read " + form["experts"].text)
    say(agreed["delta"]["heads"].number == delta.HEADS and agreed["delta"]["keys"].number == delta.KEYS and agreed["delta"]["head"].number == delta.D, "sizes of linear attention")
    say(agreed["cache_state"].number == STATE_WIDTH, "the cache's state")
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
            say(kind in [String(x) for x in materialize[KINDS]()], "a piece: " + kind)
        say(message(String(words[1]), kind, made) == String(line.removeprefix("< "), "\n"), String(line))
        seen += 1
    say(seen > 5, "examples")
    if wrong:
        exit(1)
