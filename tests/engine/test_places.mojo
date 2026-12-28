"""Checks the decisions about where a conversation goes on, without a model: for every kind of layers, thousands of questions in no order,
against a slow and simple account of what the memory really holds. Usage: test_places."""

from std.sys import exit

from memory.places import *

comptime Nothing = List[Int]  # what a return point has saved: only its numbers matter here
comptime QUESTIONS = 3000


struct Chance(Movable):
    var at: UInt64

    def __init__(out self, seed: Int):
        self.at = UInt64(seed) * 0x9E3779B97F4A7C15 + 1

    def below(mut self, n: Int) -> Int:
        self.at = self.at * 6364136223846793005 + 1442695040888963407
        return Int((self.at >> 33) % UInt64(n))


def works(now: Now[Nothing], first: Int, end: Int, at: Int) -> Bool:
    """Whether layers with a window can go on from `at`, if they know what is from `first` to `end`: they look at `window` positions."""
    if now.fixed:
        return at == end
    return at <= end and first <= max(at - now.window, 0)


def best_place(now: Now[Nothing], oldest: Int, held: List[Int], kept: List[Kept[Nothing]], ids: List[Int]) -> Int:
    """The most tokens that need no reading, by trying all."""
    var best = 0
    for i in range(-1, len(kept)):
        var same = min(common(held, ids) if i < 0 else common(kept[i].tokens, ids), len(ids) - 1)
        var points = now.points.copy() if i < 0 else kept[i].points.copy()
        for at in range(best + 1, same + 1):
            var can = not now.partly or (i < 0 and (at == oldest if now.fixed else oldest <= max(at - now.window, 0)))
            for p in points:
                can = can or works(now, p.first, p.end, at)
            if can:
                best = at
    return best


def walk(name: String, var now: Now[Nothing]) raises -> Bool:
    var chance = Chance(1)
    var kept = List[Kept[Nothing]]()
    var talks: List[List[Int]] = [[1, 2, 3]]
    var reused = 0
    var total = 0
    var lowest = 0  # the first position that the circle really has
    for question in range(QUESTIONS):
        var which = chance.below(len(talks))
        var ids = talks[which].copy()
        if chance.below(3) == 0:
            ids.shrink(1 + chance.below(len(ids)))
        for _ in range(1 + chance.below(60)):
            ids.append(chance.below(3))
        var found = now.find(kept, ids)
        var best = best_place(now, lowest, now.held, kept, ids)
        if found.tokens != best:
            print("FAIL", name, "question", question, ": goes on at", found.tokens, "but could at", best)
            return False
        var known = common(now.held, ids)
        for k in kept:
            known = max(known, common(k.tokens, ids))
        var at = found.tokens
        var points = now.points.copy()
        if found.kept >= 0:
            points = kept[found.kept].points.copy()
        if chance.below(3) == 0 or found.kept >= 0:  # to RAM
            var mine = now.points.copy()
            for p in now.last_points():
                if p[0] < lowest or p[1] > len(now.held):
                    print("FAIL", name, "question", question, ": saves what is not there")
                    return False
                mine.append(Point[Nothing](p[0], p[1], [], 0))
            kept.append(Kept[Nothing](now.held.copy(), now.asked, [], mine^))
            if len(kept) > 4:
                _ = kept.pop(0)
        if found.kept >= 0:
            now.held = List[Int](ids[:at])
            now.points = points.copy()
            now.wishes.clear()
        if found.point >= 0:
            now.oldest = at if now.fixed else max(at - now.window, 0)
            lowest = now.oldest
        now.ask(len(ids), at, min(known, len(ids) - 1), found.kept >= 0, 4 if now.fixed else 0)
        reused += at
        total += len(ids)
        while at < len(ids):  # reads it in pieces
            var end = min(at + 1 + chance.below(40), len(ids))
            if chance.below(4) == 0:
                now.wish(at)
            var before = lowest if at else 0
            var could = List[Int]()  # positions to go back to that VRAM still knows
            for p in now.wishes:
                if 0 < p <= at and works(now, before, at, p):
                    could.append(p)
            for p in now.overwrite(at, end):
                if p[0] < before or p[1] > at:
                    print("FAIL", name, "question", question, ": a return point is saved too late")
                    return False
                now.points.append(Point[Nothing](p[0], p[1], [], 0))
            for p in now.points:
                if p.end > at:
                    print("FAIL", name, "question", question, ": a return point knows tokens that are no longer there")
                    return False
            now.held.extend(Span(ids)[at:end])
            lowest = end if now.fixed else max(before, end - now.circle)
            for p in could:
                var still = not now.partly or works(now, lowest, end, p)
                for point in now.points:
                    still = still or works(now, point.first, point.end, p)
                if not still:
                    print("FAIL", name, "question", question, ": the way back to", p, "is lost")
                    return False
            if now.partly and now.oldest != lowest:
                print("FAIL", name, "question", question, ": position", lowest, "is the oldest, not", now.oldest)
                return False
            at = end
        if len(talks) < 6:
            talks.append(ids^)
        elif len(ids) > 400:
            talks[which] = [chance.below(3)]
        else:
            talks[which] = ids^
    print("OK  ", name, "-", QUESTIONS, "questions,", 100 * reused // total, "% of the tokens not read again")
    return True


def main() raises:
    var good = walk("layers that remember everything", Now[Nothing](partly=False, fixed=False, window=0, circle=0))
    good = walk("layers with a window", Now[Nothing](partly=True, fixed=False, window=64, circle=128)) and good
    good = walk("layers of a fixed size", Now[Nothing](partly=True, fixed=True, window=0, circle=0)) and good
    if not good:
        exit(1)
