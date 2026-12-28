"""Checks that the engine has room for everything at once: with as many experts in VRAM as it likes, it must still read the longest pieces
after every other kind of step has taken its share. It would fail there with "out of memory". And that a step that fails gives back what it took.

Usage: test_room PREPARED_FOLDER MODEL.gguf
"""

from std.sys import argv

from device.nvidia import Gpu
from follow import *
from runtime.runner import TRIED


def main() raises:
    var checks = Checks()
    var e = Engine(Prepared(String(argv()[1]), String(argv()[2])), Settings(32768))
    e.warm_up()
    print(e.experts.slots, "of", e.about.experts, "experts of each layer in VRAM")

    def some(n: Int, seed: Int) -> List[Int]:
        var out = List[Int]()
        for i in range(n):  # tokens that differ, so that many experts are in use
            out.append(1000 + (seed + i) * 7919 % 50000)
        return out^

    var long = e.about.chunk
    for round in range(3):
        try:
            var at = 0
            for n in [long, 1, 2, 4, 8, 3, long, 300, long - 1, long]:
                e.step(some(n, round * 100000 + at), at)
                at += n
            for right in [1, 3]:
                var draft = some(TRIED, at)
                e.try_out(draft, at, True)
                e.take_back(draft, at, right, go_on=True)
                at += right
            e.step(some(long, at), at)
            at += long
            checks.say(True, String("round ", round + 1, ": ", at, " tokens in pieces of all sizes"))
        except problem:
            checks.say(False, String("round ", round + 1, ": ", problem))
        e.past.forget()
    fail(e, checks)
    checks.end()


def fail(mut e: Engine, mut checks: Checks) raises:
    """Many steps that MAX refuses, as a row has too few numbers for the graph. Afterwards the engine goes on as before."""
    ref r = e.runner
    var ids = [1000, 2000, 3000]
    e.step(ids, 0)
    var right = e.runner.likeliest()
    var before = Gpu().free()
    var refused = 0
    var width = r.width
    for _ in range(200):
        r.width = width - 1
        try:
            r.read(e.about.chunk, True)
        except:
            refused += 1
    r.width = width
    checks.say(refused == 200, "steps with inputs of a wrong size are refused")
    checks.say(before - Gpu().free() < 16 * MIB, "and take no memory of the GPU")
    e.past.forget()
    e.step(ids, 0)
    checks.say(e.runner.likeliest() == right, "the next step is right again")
