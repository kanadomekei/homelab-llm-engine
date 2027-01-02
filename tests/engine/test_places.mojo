"""Checks the decisions about where a conversation goes on, without a model: for every kind of layers, thousands of questions in no order,
against a slow and simple account of what the memory really holds. Then how much RAM conversations may take, and that none is lost that
could stay: with the engine's own code and small layers, in the PC's memory instead of the GPU's. And what the engine is told when it starts.
Usage: test_places."""

from max.gpu.host import DeviceContext
from std.ffi import external_call
from std.sys import CompilationTarget, exit

from base.system import MIB, remove_file, zero
from front.arguments import Arguments
from memory.conversations import Conversations, WORTH_IT
from memory.disk import Disk, SLOTS
from memory.layers import Here, Layers, Memory
from memory.places import *
from runtime.budget import FOR_OTHERS, MOST_KEPT, ram_limit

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


def say(good: Bool, what: String) -> Bool:
    print("OK  " if good else "FAIL", what)
    return good


def ram_rule() -> Bool:
    """The limit for conversations, with any amounts of RAM."""
    var chance = Chance(2)
    for _ in range(QUESTIONS):
        var point = chance.below(200) * MIB
        var needs = chance.below(2) == 0
        var least = 2 * point if needs else 0
        var limit = 0
        for _ in range(6):  # questions
            var used = chance.below(limit // MIB + 1) * MIB
            var available = chance.below(20000) * MIB
            var new = ram_limit(limit, used, available, point, needs)
            var half = max(available - FOR_OTHERS, 0) // 2
            if new < limit or new < least or new < min(used + half, MOST_KEPT) or new > max(limit, least, min(used + half, MOST_KEPT)):
                var with_ = String("with ", available // MIB, " MiB of RAM free and ", used // MIB, " used")
                return say(False, String(with_, ", the limit goes from ", limit // MIB, " to ", new // MIB))
            limit = new
    return say(
        ram_limit(0, 0, 3 << 30, 63 * MIB, False) == 0
        and ram_limit(0, 0, 3 << 30, 63 * MIB, True) == 126 * MIB
        and ram_limit(0, 0, 6 << 30, 63 * MIB, True) == 512 * MIB
        and ram_limit(512 * MIB, 500 * MIB, 3 << 30, 63 * MIB, True) == 512 * MIB
        and ram_limit(126 * MIB, 0, 30 << 30, 63 * MIB, True) == 2048 * MIB,
        "the RAM for conversations grows when the PC has more, and never shrinks",
    )


def small(gpu: DeviceContext[], kind: String, limit: Int, var folder: String = "") raises -> Conversations:
    """What the engine has, with layers of a few bytes. `kind`: of the layer beside the one that remembers everything."""
    var about: List[Memory] = [Memory("all", "fp8", [2, 4096, 1, 1])]
    if kind != "fixed":
        about.append(Memory("window", "fp8", [2, 128, 1, 4]))
    if kind != "window":
        about.append(Memory("fixed", "f32", [100]))
    var memory = List[Here]()
    for m in about:
        memory.append(gpu.enqueue_create_buffer[DType.uint8](m.size()))
    return Conversations(Layers(gpu, memory^, about^, 64 if kind != "fixed" else 0), limit, Disk(folder^, 1))


def ask(mut past: Conversations, ids: List[Int], written: Int) raises -> Int:
    """Reads a question as runtime/reading.mojo does, and writes an answer. Returns how many tokens were known."""
    var begun = past.recall(ids)
    var at = begun
    var pieces = 0
    while at < len(ids):
        var end = past.piece(at, begun, len(ids), 40, pieces)
        past.overwrite(at, end)
        past.written(Span(ids)[at:end], at)
        at = end
        pieces += 1
        past.piece_read(at, begun, len(ids))
    for i in range(written):
        past.overwrite(at, at + 1)
        past.written([1000 + i % 50], at)
        at += 1
    return begun


def little_ram(gpu: DeviceContext[], kind: String, points: Int) raises -> Bool:
    """Conversations in no order, with room for so many return points, which sometimes grows a little. What a model with a memory of fixed size
    needs for its next question must always be there, and the limit holds but for one point."""
    var chance = Chance(points + 3)
    var past = small(gpu, kind, 0)
    var point = past.vram.layers.one_point()
    past.set_limit(points * point)
    var talks: List[List[Int]] = [[1, 2, 3, 4, 5]]
    var last = -1  # the one that is in VRAM
    var waited = 0
    for question in range(QUESTIONS // 3):
        var which = chance.below(len(talks)) if chance.below(3) == 0 else max(last, 0)
        var n = len(talks[which])
        for _ in range(5 + chance.below(200)):
            talks[which].append(chance.below(900))
        var most = len(talks[which]) - 1
        var known = ask(past, talks[which], chance.below(200))
        if which == last and points and known < min(n - TAIL, most):  # what it has written is left out now
            return say(False, String(kind, ", ", points, " points, question ", question, ": goes on at ", known, " of ", n))
        if past.used() > past.ram.limit + point:
            return say(False, String(kind, ", ", points, " points, question ", question, ": ", past.used(), " bytes of ", past.ram.limit))
        last = which
        if len(talks[which]) > 2000:
            talks[which] = [chance.below(900), 2, 3, 4, 5]
            last = -1
        if len(talks) < 4:
            talks.append([chance.below(900), 7, 8, 9, 10])
        if chance.below(20) == 0:  # a short one comes while it writes
            var all = past.held().copy()
            all.append(1)
            var asked = past.vram.now.asked
            if past.pause(20):
                waited += 1
                _ = ask(past, [901, 902, 903, 904, 905, 906], 20)
                if past.resume(all, asked) != len(all) - 1:
                    return say(False, String(kind, ", ", points, " points, question ", question, ": one that waited was forgotten"))
        if points and chance.below(200) == 0:
            past.set_limit(past.ram.limit + point)
    var what = String("a layer of kind ", kind, " and RAM for ", points, " return points, later a little more")
    return say(True, String(what, ": the next question finds what it needs; ", waited, " waited for a short one"))


def growing(gpu: DeviceContext[]) raises -> Bool:
    var past = small(gpu, "both", 0)
    var nothing = (past.tail, past.sparse, past.ram.limit)
    var no = past.grow(WORTH_IT - 1)
    var yes = past.grow(WORTH_IT)
    var less = past.grow(0)
    var little = small(gpu, "both", 1)
    var forgets = little.forgets(100)
    _ = little.grow(2 * WORTH_IT)
    return say(
        nothing[0] == 0
        and nothing[1] > 1
        and nothing[2] == 0
        and not no
        and yes
        and not less
        and forgets
        and not little.forgets(100)
        and (past.tail, past.sparse, past.ram.limit) == (TAIL, 1, WORTH_IT),
        "when the limit grows, all that follows from it does",
    )


def one_by_one(gpu: DeviceContext[], a: List[Int], b: List[Int], folder: String) raises -> Bool:
    """Each is saved when there is no other one in RAM: the second must not take the place of the first one's file."""
    var past = small(gpu, "both", 1 << 20, folder)
    _ = ask(past, a, 700)
    var all = past.held().copy()
    _ = past.store()
    past.forget()
    _ = ask(past, b, 700)
    _ = past.store()
    past.forget()
    all.append(1)
    var good = len(past.disk.files) == 2 and ask(past, all, 0) == len(all) - 1
    for slot in range(SLOTS):
        remove_file(past.disk.path(slot))
    return good


def another(gpu: DeviceContext[], head: Int, question: Int) raises -> Bool:
    """Two conversations with the same first `head` tokens. The first one's only question has so many more, and what begins an answer after it:
    it is no earlier state of the other one, neither in RAM nor on the SSD."""

    def talk(first: Int, n: Int) {imm} -> List[Int]:
        var out = List[Int]()
        for i in range(head):
            out.append(i)
        for i in range(n):
            out.append(first + i)
        for i in range(6):  # the question's end, and the beginning of an answer
            out.append(5000 + i)
        return out^

    var a = talk(2000, question)
    var b = talk(3000, 50)
    var next_one = List[Int](Span(a)[: len(a) - TAIL])
    next_one.extend([1, 2, 3, 4, 5, 6, 7, 8])
    var folder = String("/tmp/skiff-places.", external_call["getpid", Int32](), "/")
    var alone = one_by_one(gpu, a, b, folder)
    var past = small(gpu, "both", 1 << 20, folder)
    _ = ask(past, a, 700)
    _ = ask(past, b, 700)
    var all = past.held().copy()
    var in_ram = len(past.ram.kept)
    var files = past.store()
    past.forget()
    _ = ask(past, a, 800)  # once more, with a longer answer: in the place of the old one
    past.ram.kept.clear()
    var in_place = past.store() == 1 and len(past.disk.files) == 2
    _ = ask(past, next_one, 700)
    in_place = in_place and past.store() == 1 and len(past.disk.files) == 2
    past.forget()
    var again = small(gpu, "both", 1 << 20, folder)  # the engine starts again
    all.append(1)
    var back = ask(again, all, 0)
    for slot in range(SLOTS):
        remove_file(past.disk.path(slot))
    var path = zero(folder)
    _ = external_call["rmdir", Int32](Int(path.unsafe_ptr()))
    _ = path^
    var what = String("a question of ", question, " tokens, after ", head, " as in another one: ", in_ram, " kept in RAM, ", files, " files, ")
    if not alone:
        what += "the first one was lost when the other was saved later; "
    return say(alone and in_ram == 1 and files == 2 and in_place and back == len(all) - 1, String(what, back, " of ", len(all) - 1, " tokens known later"))


def earlier_states() -> Bool:
    """An earlier state is one whose question another conversation has, but for the template's words after it."""
    var chance = Chance(4)
    for _ in range(QUESTIONS):
        var head = chance.below(2000)
        var question = 1 + chance.below(40)
        var closing = TAIL + 1 + chance.below(5)  # it ends the question, and begins an answer
        var asked = head + question + closing
        var tokens = asked + chance.below(1000)
        var left_out = chance.below(TAIL + 1)
        var read = 1 + chance.below(asked - 1)
        if not is_earlier_state(asked, tokens, asked - left_out) or not is_earlier_state(asked, read, read):
            return say(False, String("a question of ", asked, " tokens, of which the next one has ", asked - left_out, ", is taken for another"))
        if is_earlier_state(asked, tokens, head + chance.below(question)) or is_earlier_state(asked, read, min(read - 1, head)):
            return say(False, String("a question that begins at ", head, " of ", asked, " is taken for that of another conversation"))
    return say(True, "which conversation is an earlier state of another one")


def told() raises -> Bool:
    """What the engine is told when it starts."""
    var right = Arguments()
    right.names = ["length", "keep", "spec"]
    right.values = ["4096", "-1", "off"]
    var good = right.number("length", 1, least=1) == 4096 and right.number("keep", 0, least=-1) == -1 and right.number("chunk", 7) == 7
    good = good and not right.is_on("spec", "on") and right.is_on("measure", "on") and not right.is_on("measure", "off")
    for word in ["of", "", "ON", "true", "32k", "-2", "1.5"]:
        var wrong = Arguments()
        wrong.names = ["spec", "chunk"]
        wrong.values = [String(word), String(word)]
        try:
            _ = wrong.is_on("spec", "on")
            good = False
        except:
            pass
        try:
            _ = wrong.number("chunk", 0)
            good = False
        except:
            pass
    return say(good, "settings that are neither on nor off, or no number, are refused")


def main() raises:
    var good = walk("layers that remember everything", Now[Nothing](partly=False, fixed=False, window=0, circle=0))
    good = walk("layers with a window", Now[Nothing](partly=True, fixed=False, window=64, circle=128)) and good
    good = walk("layers of a fixed size", Now[Nothing](partly=True, fixed=True, window=0, circle=0)) and good
    good = earlier_states() and good
    good = ram_rule() and good
    good = told() and good
    var host = DeviceContext[CompilationTarget()](api="cpu")
    # the same thing, but for its type: the engine knows only that of a GPU
    var gpu = Pointer[DeviceContext[], MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=host)))[].copy()
    good = growing(gpu) and good
    for kind in ["window", "fixed", "both"]:
        for points in [0, 2, 5]:
            good = little_ram(gpu, kind, points) and good
    for head in [0, 300]:
        for question in [1, 3, 20]:
            good = another(gpu, head, question) and good
    _ = host^
    if not good:
        exit(1)
