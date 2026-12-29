"""Checks that tokens are picked as often as they should be, and quickly. Usage: test_picking."""

from std.math import exp
from std.random import random_float64, seed
from std.sys import exit

from text.picking import *
from base.system import seconds

comptime TIMES = 6000
comptime VOCAB = 200_000


def right(logits: List[Float32], temperature: Float64, top_k: Int, top_p: Float64, min_p: Float64, i: Int, order: List[Int]) -> Float64:
    """The share of the token at place `i` of the order, straight from the definition."""
    var all = 0.0
    var mine = 0.0
    var before = 0.0
    var whole = 0.0
    for k in range(len(order)):
        var p = exp(Float64(logits[order[k]] - logits[order[0]]) / temperature)
        if (top_k and k >= top_k) or p < min_p:
            break
        whole += p
    for k in range(len(order)):
        var p = exp(Float64(logits[order[k]] - logits[order[0]]) / temperature)
        if (top_k and k >= top_k) or p < min_p or before >= top_p * whole:
            break
        before += p
        all += p
        if k == i:
            mine = p
    return mine / all


def main() raises:
    seed(1)
    var logits = List[Float32](capacity=VOCAB)
    for _ in range(VOCAB):
        var x = 0.0
        for _ in range(12):
            x += random_float64()
        logits.append(Float32(2 * (x - 6)))
    var first: List[Float32] = [14, 13.5, 13, 12, 11, 9, 8.9, 8.8]
    for i in range(8):
        logits[1000 + 17_000 * i] = first[i]
    var here = Logits(unsafe_ptr=Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(logits.unsafe_ptr())), length=VOCAB)
    var order = likeliest(here, VOCAB)
    var bad = False
    # the first few, from logits that lie close together or far apart, against sorting them all
    for wide in [0.01, 1.0, 5.0, 40.0]:
        var others = List[Float32](capacity=VOCAB)
        for x in logits:
            others.append(Float32(round(Float64(x) * wide * 64) / 64))  # some are the same
        var there = Logits(unsafe_ptr=Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(others.unsafe_ptr())), length=VOCAB)
        var all = in_order(there, [i for i in range(VOCAB)], VOCAB)
        for n in [1, 16, 1024]:
            var t = seconds()
            var some = likeliest(there, n)
            var ms = (seconds() - t) * 1e3
            var good = len(some) == n and ms < 5
            for i in range(min(n, len(some))):
                good = good and some[i] == all[i]
            bad = bad or not good
            print("OK  " if good else "FAIL", "the", n, "likeliest, logits times", wide, "- in", ms, "ms")
        _ = others^
    for how in [(1.0, 0, 1.0, 0.0), (0.5, 0, 1.0, 0.0), (2.0, 0, 0.5, 0.0), (1.0, 64, 0.95, 0.0), (1.0, 3, 1.0, 0.0), (0.8, 40, 0.95, 0.05)]:
        var p = Picker(how[0], how[1], how[2], how[3], start=1)
        var seen = List[Int](length=VOCAB, fill=0)
        var t = seconds()
        for _ in range(TIMES):
            seen[p.pick(here)] += 1
        var ms = (seconds() - t) * 1e3 / TIMES
        var off = 0.0
        for i in range(8):
            off = max(off, abs(Float64(seen[order[i]]) / TIMES - right(logits, how[0], how[1], how[2], how[3], i, order)))
        bad = bad or off > 0.025
        print("OK  " if off <= 0.025 else "FAIL", "temperature", how[0], "top_k", how[1], "top_p", how[2], "min_p", how[3], "- off by", off, "in", ms, "ms a token")
    var a = Picker(1.0, start=5)
    var x = List[Int]()
    for _ in range(20):
        x.append(a.pick(here))
    a = Picker(1.0, start=5)
    var same = True
    for i in range(20):
        same = same and a.pick(here) == x[i]
    var always = Picker()
    var other = Picker(1.0, start=6)
    a = Picker(1.0, start=5)
    for i in range(20):  # another answer in between changes nothing
        _ = other.pick(here)
        same = same and a.pick(here) == x[i]
    var t = seconds()
    for _ in range(1000):
        same = same and always.pick(here) == order[0]
    print("OK  " if same else "FAIL", "the same start gives the same answer, and without chance the likeliest, in", seconds() - t, "ms")
    _ = logits^
    if bad or not same:
        exit(1)
