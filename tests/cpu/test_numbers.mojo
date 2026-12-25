"""Compares every logit of a prompt and of single tokens after it with Python's. Usage: test_numbers PREPARED_FOLDER MODEL.gguf CASES SLOTS

CASES is what numbers_cases.py has written: CASES.ids and CASES.logits.
"""

from std.sys import argv, exit

from engine import *

comptime READ = 300  # tokens of the prompt, as in numbers_cases.py


def main() raises:
    var e = Engine(Model(String(argv()[1]), String(argv()[2])), 4096, slots=atol(argv()[4]), keep=0)
    var ids_there = Mapped(String(argv()[3]) + ".ids")
    var right = Mapped(String(argv()[3]) + ".logits")
    var ids = List[Int]()
    for i in range(ids_there.size // 4):
        ids.append(Int(peek[DType.uint32](ids_there.address, i)))
    var vocab = e.about.vocab

    def differ(step: Int) {imm} -> Int:
        var n = 0
        for i in range(vocab):
            n += Int(e.logits[i] != peek[DType.float32](right.address, step * vocab + i))
        return n

    var bad = 0
    for _ in range(2):
        e.forget()
        e.step(Span(ids)[:READ], 0)
        bad += differ(0)
        var times = List[Float64]()
        for i in range(READ, len(ids)):
            var t = seconds()
            e.step(Span(ids)[i : i + 1], i)
            times.append((seconds() - t) * 1e3)
            bad += differ(i - READ + 1)
        sort(times)
        print(t"{len(times)} tokens at {times[len(times) // 2]} ms")
    var c = e.counters()
    print("OK  " if bad == 0 else "FAIL", bad, "of", 2 * (len(ids) - READ + 1) * vocab, "numbers differ from Python's;", c.copied, "of", c.needed, "experts copied,", c.refused, "refused")
    _ = right^
    if bad:
        exit(1)
