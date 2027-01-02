"""Checks that tokens are picked as often as they should be, and quickly; that the same seed gives the same ones as ever; and that a model
that computes no numbers is noticed. Usage: test_picking."""

from std.math import exp
from std.random import random_float64, seed
from std.sys import exit

from text.picking import *
from base.system import seconds
from chance import Chance, say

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


def as_recorded() raises -> Bool:
    """RECORDED comes from the code before `pick_fitting` was the only loop of its kind (commit cc45329)."""
    comptime RECORDED = UInt64(7163754167242550394)
    var chance = Chance(7)
    var number = UInt64(0)
    var first = String()
    for how in [(0.0, 0, 1.0, 0.0), (1.0, 0, 1.0, 0.0), (0.7, 40, 0.95, 0.05), (1.5, 0, 0.9, 0.0), (4.0, 300, 1.0, 0.0), (1.0, 0, 1.0, 0.1)]:
        for start in range(20):
            var p = Picker(how[0], how[1], how[2], how[3], start)
            for _ in range(5):
                var logits = [Float32(chance.below(4096)) / 256 for _ in range(3000)]
                var free = p.pick(logits)
                for token in [free, p.pick_fitting(Span(logits), seldom)]:
                    number = (number ^ UInt64(token)) * 1099511628211
                    if start < 2:
                        first += String(token, " ")
    return say(number == RECORDED, "the same seeds give the same tokens as ever" if number == RECORDED else String(number, ": ", first))


def seldom(token: Int) -> Bool:
    return token % 97 == 5


def nothing(token: Int) -> Bool:
    return False


def no_numbers() raises -> Bool:
    """One NaN is enough, wherever it stands and however a token is picked."""
    var good = True
    for place in [0, 17, 4095, 4097]:
        var logits = List[Float32](length=4100, fill=1)
        var always = Picker()
        good &= always.pick_fitting(Span(logits), nothing) == NO_TOKEN_FITS
        logits[place] = Float32(0) / Float32(0)
        for how in [(0.0, 0, 1.0), (1.0, 0, 1.0), (1.0, 40, 1.0), (1.0, 0, 0.9)]:
            for fitting in [False, True]:
                var p = Picker(how[0], how[1], how[2], start=1)
                try:
                    _ = p.pick_fitting(Span(logits), seldom) if fitting else p.pick(logits)
                    good = False
                except problem:
                    good &= "NaN" in String(problem)
    return say(good, "a model that computes no numbers is an error")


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
    var here = Span(logits)
    var order = likeliest(here, VOCAB)
    var bad = False
    # the first few, from logits that lie close together or far apart, against sorting them all
    for wide in [0.01, 1.0, 5.0, 40.0]:
        var others = List[Float32](capacity=VOCAB)
        for x in logits:
            others.append(Float32(round(Float64(x) * wide * 64) / 64))  # some are the same
        var there = Span(others)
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
    same = as_recorded() and same
    same = no_numbers() and same
    if bad or not same:
        exit(1)
