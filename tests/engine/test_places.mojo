"""Checks the decisions about where a conversation goes on, without a model: for every kind of layers, thousands of questions in no order,
against a slow and simple account of what the memory really holds. Then that no conversation is lost that could stay, that the limit for RAM
holds all the time, and that what comes back is byte for byte what was there: with the engine's own code and small layers, in the PC's memory
instead of the GPU's. And what the engine is told when it starts. Usage: test_places."""

from max.gpu.host import DeviceContext
from std.ffi import external_call
from std.sys import CompilationTarget, exit

from base.system import remove_file, zero
from chance import Chance, say
from front.arguments import Arguments
from front.service import TURN, Turn
from memory.conversations import Conversations, WORTH_IT
from memory.disk import Disk, SLOTS
from memory.layers import Here, Layers
from memory.ram import full_point, one_less
from memory.stored import others_part, write
from memory.vram import Saved
from plan.places import *
from plan.shapes import Memory, Shapes

comptime Nothing = List[Int]  # what a return point has saved: only its numbers matter here
comptime QUESTIONS = 3000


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
    return Conversations(Layers(gpu, memory^, Shapes(about^, 64 if kind != "fixed" else 0)), limit, Disk(folder^, 1))


def marks(ids: List[Int]) -> List[UInt64]:
    """A number for every position that depends on all tokens up to there, as what a model remembers does. The first is for no token at all."""
    var out: List[UInt64] = [0]
    for t in ids:
        out.append((out[len(out) - 1] + UInt64(t) + 1) * 0x9E3779B97F4A7C15 ^ 0x5555)
    return out^


def each_byte(past: Conversations, first: Int, end: Int, marks: List[UInt64], write: Bool) raises:
    """In place of a model: writes the positions from `first` to `end` of every layer, or finds out whether they are as they were written."""
    ref layers = past.vram.layers
    layers.gpu.synchronize()
    for l in range(len(layers.memory)):
        ref about = layers.shapes.about[l]
        var bytes = Span(unsafe_ptr=Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(layers.memory[l].unsafe_ptr())), length=about.size())

        def one(at: Int, mark: UInt64) raises {imm}:
            var right = UInt8((mark >> UInt64(8 * (at % 8))) & 255)
            if write:
                bytes[at] = right
            elif bytes[at] != right:
                raise Error("layer ", l, " of ", about.kind, " does not know the tokens up to ", end)

        if about.fixed():
            for at in range(len(bytes) if end else 0):
                one(at, marks[end])
            continue
        var oldest = first if write or about.kind == "all" else max(first, end - 64)
        for position in range(oldest, end):
            for i in range(2):  # keys, values
                var row = (i * about.positions() + position % about.positions()) * about.row()
                for at in range(row, row + about.row()):
                    one(at, marks[position + 1] + UInt64(i))


def within(past: Conversations) raises:
    if past.used() > past.ram.limit:
        raise Error(past.used(), " bytes of RAM are used, and the limit is ", past.ram.limit)


def ask(mut past: Conversations, ids: List[Int], written: Int) raises -> Int:
    """Reads a question as runtime/reading.mojo does, and writes an answer. Returns how many tokens were known. The limit holds all the time,
    and what comes back is what was there."""
    var all = ids.copy()
    for i in range(written):
        all.append(1000 + i % 50)
    var marks = marks(all)
    var begun = past.recall(ids)
    within(past)
    each_byte(past, 0, begun, marks, write=False)
    var at = begun
    var pieces = 0
    while at < len(ids):
        var end = past.piece(at, begun, len(ids), 40, pieces)
        past.overwrite(at, end)
        within(past)
        each_byte(past, at, end, marks, write=True)
        past.written(Span(ids)[at:end], at)
        at = end
        pieces += 1
        past.piece_read(at, begun, len(ids))
    for _ in range(written):
        past.overwrite(at, at + 1)
        within(past)
        each_byte(past, at, at + 1, marks, write=True)
        past.written([all[at]], at)
        at += 1
    return begun


def little_ram(gpu: DeviceContext[], kind: String, points: Int) raises -> Bool:
    """Conversations in no order, with room for so many return points, which sometimes grows a little. What a model with a memory of fixed size
    needs for its next question must always be there."""
    var chance = Chance(points + 3)
    var past = small(gpu, kind, 0)
    var point = past.vram.layers.shapes.one_point()
    past.set_limit(points * point)
    var talks: List[List[Int]] = [[1, 2, 3, 4, 5]]
    var last = -1  # the one that is in VRAM
    var waited = 0
    var reused = 0
    var total = 0
    for question in range(QUESTIONS // 3):
        var which = chance.below(len(talks)) if chance.below(3) == 0 else max(last, 0)
        var n = len(talks[which])
        for _ in range(5 + chance.below(200)):
            talks[which].append(chance.below(900))
        var most = len(talks[which]) - 1
        var known = ask(past, talks[which], chance.below(200))
        if which == last and points and known < min(n - TAIL, most):  # what it has written is left out now
            return say(False, String(kind, ", ", points, " points, question ", question, ": goes on at ", known, " of ", n))
        reused += known
        total += len(talks[which])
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
                each_byte(past, 0, len(all) - 1, marks(all), write=False)
        if points and chance.below(200) == 0:
            past.set_limit(past.ram.limit + point)
    var what = String("a layer of kind ", kind, " and RAM for ", points, " return points, later a little more")
    return say(True, String(what, ": the next question finds what it needs, and ", 100 * reused // total, "% are not read again; ", waited, " waited for a short one"))


def taking_turns(gpu: DeviceContext[], kind: String) raises -> Bool:
    """Two long conversations, asked short questions in turn, with less and less RAM. As long as the one that is not in VRAM has room there,
    nothing is read twice: with room for both, and with so little that they must change places."""
    var past = small(gpu, kind, 0)
    var point = past.vram.layers.shapes.one_point()
    # What one takes: return points at its end, for its next question, and the one that is being made; those of a window reach back further
    var one = past.vram.layers.shapes.far_bytes(1800) + (5 if kind == "window" else 4) * point
    var limit = 3 * one
    var changed = 0
    while limit >= one:
        past.forget()
        past.set_limit(limit)
        past.sparse = 1000  # a question that is read in many pieces would fill the RAM with return points, and the other one would have to go
        var talks: List[List[Int]] = [[1], [2]]
        for turn in range(6):  # with every question there are more return points
            ref ids = talks[turn % 2]
            var before = len(ids)
            for i in range(1200 if turn < 2 else 30):
                ids.append((turn * 13 + i * 7) % 900)
            var known = ask(past, ids, 20)
            if turn > 1 and known < before - TAIL:
                return say(False, String(kind, ": with ", limit, " bytes, question ", turn, " goes on at ", known, " of ", before))
            var in_ram = False
            for k in past.ram.kept:
                in_ram = in_ram or k.tokens[0] == ids[0]
            if turn > 1 and not in_ram:
                changed += 1
        limit -= point // 2
    var what = String("two long conversations in turn beside a layer of kind ", kind, ", with RAM for both or for one of them; ")
    return say(changed > 0, String(what, changed, " times they changed places"))


def some_talk(first: Int, n: Int, head: Int = 0) -> List[Int]:
    """`head` tokens that all of these share, and `n` of its own."""
    var out = List[Int]()
    for i in range(head):
        out.append(i)
    for i in range(n):
        out.append(first + i % 90)
    return out^


def put_away(gpu: DeviceContext[], kind: String) raises -> Bool:
    """One waits for another, whose answer becomes so long that there is no room for both. Then it goes on to its end, and its next question, which
    leaves the answer out, still finds the way back."""
    var tried = 0
    var point = small(gpu, kind, 0).vram.layers.shapes.one_point()
    for quarters in range(8, 480):
        var past = small(gpu, kind, 1500 + quarters * point // 4)
        var a = List[Int]()
        for turn in range(3):
            a.extend(some_talk(100 * turn, 400))
            _ = ask(past, a, 20)
        var all = past.held().copy()
        all.append(1)
        var b = some_talk(700, 600)
        if not past.pause(len(b)):
            continue
        _ = ask(past, b, 300)
        if past.pause():
            continue  # there is room for both
        tried += 1
        var at = past.resume(all, len(a))
        within(past)
        each_byte(past, 0, at, marks(all), write=False)
        var known = ask(past, List[Int](a[: len(a) - TAIL]) + some_talk(800, 30), 0)
        if at != len(all) - 1 or known < len(a) - TAIL:
            return say(False, String(kind, ", ", past.ram.limit, " bytes: one that waited goes on at ", at, " of ", len(all), ", its next question at ", known))
    return say(tried > 0, String("one that waited for a long answer finds its way back beside a layer of kind ", kind, "; ", tried, " times there was no room for both"))


def half_read(gpu: DeviceContext[], kind: String) raises -> Bool:
    """Two questions are read and answered in turn, as front/service.mojo does it, with any amount of RAM: both come to their end, nothing is
    read in vain, and the limit holds, even for one that has hardly begun when it must wait."""
    var chance = Chance(6)
    var changes = 0
    for time in range(400):
        var past = small(gpu, kind, 1500 + chance.below(9000))
        var short = time % 4 > 1  # the first one, which waits after its first piece while the other one reads many
        if time % 2:
            _ = ask(past, some_talk(900, 300 + chance.below(900)), 30)
        var all = List[List[Int]]()
        var asked = List[Int]()
        for i in range(2):
            all.append(some_talk(100 * i, 50 + chance.below(100 if short and i == 0 else 1200)))
            asked.append(len(all[i]))
            for _ in range(chance.below(200)):  # its answer
                all[i].append(1000 + chance.below(50))
        var open: List[Int] = [0]
        var waits_to_begin = True
        var begun = past.recall(List[Int](all[0][: asked[0]]))
        var begins = [begun, 0]
        var at = [begun, 0]
        var turns = 0
        while len(open):
            turns += 1
            if turns > 2000:
                return say(False, String(kind, ", ", past.ram.limit, " bytes: two that take turns never end"))
            var i = open[0]
            var n = asked[i]
            var right = marks(all[i])
            for piece in range(1 if short and i == 0 else 1 + chance.below(16 if short else 4)):
                if at[i] == len(all[i]):
                    break
                var end = at[i] + 1 if at[i] >= n else past.piece(at[i], begins[i], n, 40, piece + 1)
                past.overwrite(at[i], end)
                within(past)
                each_byte(past, at[i], end, right, write=True)
                past.written(Span(all[i])[at[i] : end], at[i])
                at[i] = end
                if end <= n:
                    past.piece_read(end, begins[i], n)
            if at[i] == len(all[i]):
                _ = open.pop(0)
            elif not waits_to_begin and len(open) == 1:
                continue
            elif not past.pause(asked[1] if waits_to_begin else 0):
                continue
            else:
                changes += 1
                _ = open.pop(0)
                open.append(i)
            within(past)
            if waits_to_begin:
                waits_to_begin = False
                open.insert(0, 1)
                at[1] = past.recall(List[Int](all[1][: asked[1]]))
                begins[1] = at[1]
            elif len(open):
                var next_one = open[0]
                var known = past.resume(List[Int](all[next_one][: at[next_one]]) + [1], asked[next_one])
                if known != at[next_one]:
                    return say(False, String(kind, ", ", past.ram.limit, " bytes: one that waited goes on at ", known, " of ", at[next_one]))
            else:
                break
            within(past)
            each_byte(past, 0, at[open[0]], marks(all[open[0]]), write=False)
    return say(changes > 0, String("two questions in turn beside a layer of kind ", kind, ", with any amount of RAM: both are answered, after ", changes, " changes"))


def branching(gpu: DeviceContext[], kind: String) raises -> Bool:
    """One begins like an older one, which is then the last one used: it must not go before those that nobody has asked for since."""
    var point = small(gpu, kind, 0).vram.layers.shapes.one_point()
    var forgotten = 0
    for limit in range(2000, 20000, point // 2):
        var known: List[Int] = []
        for who in range(2):
            var past = small(gpu, kind, limit)
            past.sparse = 1000  # few return points
            _ = ask(past, some_talk(2000, 700), 50)
            var older = past.held().copy()
            _ = ask(past, some_talk(3000, 400, head=300), 50)
            _ = ask(past, some_talk(4000, 400, head=300), 50)
            var used = past.held().copy()
            _ = ask(past, some_talk(5000, 700), 50)
            _ = ask(past, some_talk(6000, 400, head=300), 50)
            _ = ask(past, some_talk(7000, 700), 50)
            known.append(ask(past, (used.copy() if who else older.copy()) + [1], 0))
        if known[0] == 750 and known[1] < 750:
            return say(False, String(kind, ", ", limit, " bytes: the one used last is forgotten first"))
        forgotten += Int(known[0] < 750 and known[1] == 750)
    return say(forgotten > 0, String("one that another one branches off from stays longest beside a layer of kind ", kind))


def long_question(gpu: DeviceContext[], kind: String) raises -> Bool:
    """Two conversations are in RAM when a long question comes, which leaves a return point after every piece. As long as there is room for the
    three with a few points each, the two must still be known, whichever of them had many points itself."""
    var shapes = small(gpu, kind, 0).vram.layers.shapes.copy()
    var point = full_point(shapes)
    # their tokens, six points for each (one more is under way), and for a window what reaches back to the last question
    var least = shapes.far_bytes(700 + 400 + 2100) + 3 * (FEW + 3) * point
    var lost = 0
    var tried = 0
    for limit in range(least, 4 * least, 2 * point):
        for first in [0, 1]:  # that had the long one
            var past = small(gpu, kind, limit)
            past.sparse = 1
            var talks: List[List[Int]] = [[], []]
            for i in range(2):
                _ = ask(past, some_talk(1000 * (i + 1), 600 if i == first else 300), 50)
                talks[i] = past.held().copy()
            _ = ask(past, some_talk(3000, 2000), 50)
            for i in range(2):
                tried += 1
                lost += Int(ask(past, talks[i] + [1, 2, 3], 1) < len(talks[i]))
    return say(lost == 0, String("a long question beside a layer of kind ", kind, " makes the engine forget others ", lost, " of ", tried, " times"))


def parting() raises -> Bool:
    """Where a conversation parted from one that is gone is a place to go back to, also when RAM is short: a third one may begin like them."""
    var points = List[Point[Saved]]()
    for end in [1000, 1500, 1600, 3000, 5000, 7000, 9000]:
        points.append(Point[Saved](end - 1, end, [], end))
    var k = Kept[Saved](List[Int](length=9000, fill=0), 7000, [], points^)
    k.shared = 1500
    while True:
        var fewer = one_less(k, window=0)
        if len(fewer) == len(k.points):
            break
        k.points = fewer^
    var stays = False
    for p in k.points:
        stays = stays or p.end == 1500
    return say(stays and len(k.points) == FEW, "the place where two conversations parted stays when return points must go")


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
    _ = external_call["rmdir", Int32](path.unsafe_ptr())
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


def fewer_saved() -> Bool:
    """The return points that go to the SSD, of conversations with any: what the next question needs is always among them."""
    var chance = Chance(5)
    var left_out = 0
    for _ in range(QUESTIONS):
        var window = 64 * chance.below(2)  # 0: of a fixed size
        var points = List[Point[Nothing]]()
        var end = 0
        for i in range(chance.below(16)):
            end += 1 + chance.below(600) if i == 0 or chance.below(8) else 0  # some end at the same place
            points.append(Point[Nothing](max(end - window - chance.below(40), 0) if window else end - 1, end, [], i))
        if len(points) > 2 and chance.below(3) == 0:  # one that was made late
            points.append(points.pop(chance.below(len(points))))
        var k = Kept[Nothing](List[Int](length=end, fill=0), max(end - chance.below(700), 1), [], points.copy())
        k.began = max(k.asked - chance.below(700), 0)
        var ends = List[Int]()
        for p in points:
            if p.end not in ends:
                ends.append(p.end)
        var parts = List[Int]()
        for _ in range(chance.below(3)):
            parts.append(1 + chance.below(end + 1))
        var which = best_points(k, parts, window)
        if len(which) != min(len(ends), FEW):
            return say(False, String(len(which), " of ", len(points), " return points are saved"))
        for i in range(1, len(which)):
            if points[which[i - 1]].end >= points[which[i]].end:
                return say(False, "the return points that are saved have another order, or one is there twice")
        for most in range(FEW, len(ends)):
            if len(best_points(k, parts, window, most)) != most:
                return say(False, String("not ", most, " of ", len(ends), " return points stay"))
        left_out += len(points) - len(which)

        def same_way_back(place: Int) {imm} -> Bool:
            var all = -1
            var saved = -1
            for i in range(len(points)):
                var at = points[i].back_to(place, window)
                all = max(all, at)
                if i in which:
                    saved = max(saved, at)
            return all == saved or all == 0

        var places: List[Int] = [end, k.asked, max(k.asked - TAIL, 0), k.began]
        if len(parts) == 1:  # for more there may be no room
            places.append(parts[0])
        for place in places:
            if not same_way_back(place):
                return say(False, String("of ", len(points), " return points for ", end, " tokens, asked ", k.asked, " from ", k.began, " on, none that is saved leads to ", place))
    return say(True, String("what a conversation needs later is saved with it; ", left_out, " return points were left out"))


def saved_with_fewer(gpu: DeviceContext[], kind: String) raises -> Bool:
    """A conversation with many return points goes to the SSD, and the engine starts again. The next question, the last one asked in another way,
    and a new conversation with the same long beginning must go on where they would have without that. So must one whose file has them all.
    Its last question is short or has many pieces, comes once or twice, and the other one that began like it may be forgotten."""
    var folder = String("/tmp/skiff-fewer.", external_call["getpid", Int32](), "/")
    var least = Int.max
    var most = 0
    var good = True
    for how in range(16):
        var all = how % 2 == 1  # the file has all points, as before there was a choice
        var last = 400 if how & 2 else 30
        var twice = how & 4 != 0
        var gone = how & 8 != 0

        def questions(mut past: Conversations) raises {imm} -> List[Int]:
            """Returns the conversation without its last question."""
            past.sparse = 1000 if gone else 1  # far from any return point, the place where they part is noted in the conversation itself
            _ = ask(past, some_talk(3000, 60, head=1000), 100)  # another one, which begins like it
            if not gone:
                _ = past.store()
            var talk = some_talk(2000, 30, head=1000)
            past.sparse = 1
            for turn in range(9):
                _ = ask(past, talk, 150)
                if gone:
                    past.ram.kept.clear()
                elif turn == 4:
                    _ = past.store()  # its own earlier state is no other conversation
                talk = past.held() + some_talk(2100 + 10 * turn, 30 if turn < 8 else last)
            var before = past.held().copy()
            _ = ask(past, talk, 150)
            if twice:
                _ = ask(past, talk, 170)
            return before^

        var past = small(gpu, kind, 1 << 20, folder)
        var before = questions(past)
        var talk = past.held().copy()
        var ways: List[List[Int]] = [talk + [1, 2, 3], List[Int](talk[: past.vram.now.asked]) + [4, 5, 6], before + [7, 8, 9], some_talk(4000, 50, head=1000)]
        var points = past.vram.points(past.vram.now.last_points())
        var k = past.vram.kept([], points^)
        if others_part(k, past.vram, past.ram, past.disk) != [1000]:
            good = say(False, String(kind, ": where others part from this conversation"))
        var slot = past.disk.slot_for(talk, [])[0]
        if all:
            var every = List[Int]()
            for i in range(len(k.points)):
                every.append(i)
            write(past.vram, past.disk, slot, k, every, from_vram=True)
        else:
            _ = past.store()
        for file in past.disk.files:
            if file.slot == slot:
                least = min(least, len(file.ends))
                most = max(most, len(file.ends))
                good = good and (all or len(file.ends) <= FEW)
        for w in range(len(ways)):
            var usual = small(gpu, kind, 1 << 20)
            _ = questions(usual)
            var expected = ask(usual, ways[w], 0)
            var again = small(gpu, kind, 1 << 20, folder)
            var known = ask(again, ways[w], 0)
            if known < expected:
                good = say(False, String(kind, ", ", how, ": way ", w, " goes on at ", known, " after the SSD, and at ", expected, " without"))
        for s in range(SLOTS):
            remove_file(past.disk.path(s))
    var path = zero(folder)
    _ = external_call["rmdir", Int32](path.unsafe_ptr())
    return say(good and least < most, String("a file with ", least, " return points beside a layer of kind ", kind, " is as good as one with all ", most))


def rewritten(gpu: DeviceContext[], kind: String) raises -> Bool:
    """Questions that write the end of the last question or answer in another way leave an old state of the conversation behind. It must not
    push out other conversations: not from the SSD, and it is the first to go from RAM."""
    var folder = String("/tmp/skiff-rewritten.", external_call["getpid", Int32](), "/")
    var good = True
    for how in range(3):
        var answers = how != 1
        var past = small(gpu, kind, 1 << 20, folder)
        if not answers:
            past.sparse = 1000  # then the only way back is far from the end, and the old state is not the first to go
        var talks = List[List[Int]]()
        for i in range(SLOTS):
            talks.append(some_talk(1000 * (i + 2), 1000))
            _ = ask(past, talks[i], 50)
        if how == 2:  # the engine starts again: then the others are only on the SSD
            _ = past.store()
            past = small(gpu, kind, 1 << 20, folder)
        if answers:
            for i in [2, 3, 2, 3] if how == 2 else [0, 1, 0, 1]:
                talks[i].extend(List[Int](length=60, fill=i))  # where there was an answer
                _ = ask(past, talks[i], 50)
        else:
            _ = ask(past, talks[0], 1)
            talks[SLOTS - 1] = List[Int](talks[SLOTS - 1][:950]) + List[Int](length=50, fill=5)
            _ = ask(past, talks[SLOTS - 1], 50)
        _ = past.store()
        for i in range(SLOTS):
            var again = small(gpu, kind, 1 << 20, folder)
            var known = ask(again, talks[i] + [1], 0)
            if known < len(talks[i]) - TAIL:
                good = say(False, String(kind, ": of conversation ", i, " only ", known, " of ", len(talks[i]), " tokens were saved"))
        if answers:
            for talk in talks:
                good = good and common(past.ram.kept[0].tokens, talk) < len(talk)
        for s in range(SLOTS):
            remove_file(past.disk.path(s))
    var path = zero(folder)
    _ = external_call["rmdir", Int32](path.unsafe_ptr())
    return say(good, String("what was written in another way pushes out no other conversation, beside a layer of kind ", kind))


def where_it_began(gpu: DeviceContext[]) raises -> Bool:
    """Where the last question began is still known when it is asked once more, also after another one, and after it has waited."""
    var past = small(gpu, "both", 1 << 20)
    _ = ask(past, some_talk(100, 600), 50)
    var ids = past.held() + some_talk(200, 300)
    var right = ask(past, ids, 50)
    var good = past.vram.now.began == right and right >= 600
    _ = ask(past, ids, 60)
    good = good and past.vram.now.began == right
    _ = ask(past, some_talk(300, 600), 50)
    _ = ask(past, ids, 70)
    good = good and past.vram.now.began == right
    var all = past.held() + [1]
    good = past.pause() and good
    _ = ask(past, some_talk(400, 600), 50)
    _ = past.resume(all, asked=len(ids))
    return say(good and past.vram.now.began == right, "where the last question began is not forgotten")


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


def asked_again() -> Bool:
    """An answer that could not make way for another one is asked again later, and not for every token."""
    var turn = Turn(100)
    var good = not turn.is_over(100) and not turn.is_over(99.9 + TURN) and turn.is_over(100 + TURN)
    turn.goes_on(100 + TURN)
    return say(good and not turn.is_over(100.1 + TURN) and turn.is_over(100 + 2 * TURN), "who could not make way is asked again after a while")


def main() raises:
    var good = walk("layers that remember everything", Now[Nothing](partly=False, fixed=False, window=0, circle=0))
    good = walk("layers with a window", Now[Nothing](partly=True, fixed=False, window=64, circle=128)) and good
    good = walk("layers of a fixed size", Now[Nothing](partly=True, fixed=True, window=0, circle=0)) and good
    good = earlier_states() and good
    good = fewer_saved() and good
    good = told() and good
    good = asked_again() and good
    var host = DeviceContext[CompilationTarget()](api="cpu")
    # the same thing, but for its type: the engine knows only that of a GPU
    var gpu = Pointer[DeviceContext[], MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=host)))[].copy()
    good = growing(gpu) and good
    good = parting() and good
    good = where_it_began(gpu) and good
    for kind in ["window", "fixed", "both"]:
        for points in [0, 2, 5]:
            good = little_ram(gpu, kind, points) and good
        good = taking_turns(gpu, kind) and good
        good = put_away(gpu, kind) and good
        good = half_read(gpu, kind) and good
        good = long_question(gpu, kind) and good
        good = branching(gpu, kind) and good
        good = saved_with_fewer(gpu, kind) and good
        good = rewritten(gpu, kind) and good
    for head in [0, 300]:
        for question in [1, 3, 20]:
            good = another(gpu, head, question) and good
    _ = host^
    if not good:
        exit(1)
