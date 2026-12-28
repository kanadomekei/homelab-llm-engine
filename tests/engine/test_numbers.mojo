"""Whether every number of a prompt and of single tokens after it is the same as when it was recorded: for changes that must not change any.

Usage: test_numbers PREPARED_FOLDER MODEL.gguf CASES    compares with CASES.ids and CASES.logits; without them it writes CASES.ids and CASES.logits.new
"""

from std.os.path import exists
from std.sys import argv, exit

from runtime.engine import *

comptime READ = 300  # tokens of the prompt
comptime WRITTEN = 100  # and after it, one by one


def main() raises:
    var e = Engine(Prepared(String(argv()[1]), String(argv()[2])), Settings(4096, keep=0))
    var cases = String(argv()[3])
    var vocab = e.about.vocab
    var ids = List[Int]()
    var record = not exists(cases + ".logits")
    if record:
        var wanted = List[UInt32]()
        for i in range(READ + WRITTEN):
            ids.append(1000 + (i * i * 7919 + i * 104729) % 49000)
            wanted.append(UInt32(ids[i]))
        with open(cases + ".ids", "w") as f:
            f.write_bytes(Span[UInt8, MutUntrackedOrigin](unsafe_ptr=Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(wanted.unsafe_ptr())), length=4 * len(wanted)))
        _ = wanted^
        e.warm_up()
        with open(cases + ".logits.new", "w") as f:

            def keep() raises {mut f, imm e, imm vocab}:
                f.write_bytes(Span[UInt8, MutUntrackedOrigin](unsafe_ptr=Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(e.runner.logits.unsafe_ptr())), length=4 * vocab))

            e.step(Span(ids)[:READ], 0)
            keep()
            for i in range(READ, len(ids)):
                e.step(Span(ids)[i : i + 1], i)
                keep()
        print("recorded", READ + WRITTEN, "tokens")
        return

    var ids_there = Mapped(cases + ".ids")
    var right = Mapped(cases + ".logits")
    for i in range(ids_there.size // 4):
        ids.append(Int(peek[DType.uint32](ids_there.address, i)))

    var most = Float32(0)  # the largest difference
    var first = -1  # and the step with the first one

    def differ(step: Int) {imm, mut most, mut first} -> Int:
        var n = 0
        for i in range(vocab):
            var away = abs(e.runner.logits[i] - peek[DType.float32](right.address, step * vocab + i))
            if not away == 0:  # also if it is no number
                n += 1
                most = max(most, away)
        if n and first < 0:
            first = step
        return n

    var bad = 0
    for _ in range(2):
        e.past.forget()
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
    var c = e.experts.counters()
    print("OK  " if bad == 0 else "FAIL", bad, "of", 2 * (len(ids) - READ + 1) * vocab, "numbers differ from the recorded ones;", c.copied, "of", c.needed, "experts copied")
    _ = right^
    if bad:
        print(t"the first of them in step {first}; the largest difference is {most}")
        exit(1)
