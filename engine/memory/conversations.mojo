"""Conversations that make way for another one go to RAM, and come back from there instead of being read again.

A token's keys and values depend only on the tokens up to it, so whatever two conversations have in common needs reading once. Moving
8,000 tokens takes about 15 ms, reading them again more than a second.

Layers that see only the last `window` tokens keep little more than those, in a circle (layers.mojo). To go back further, the engine
leaves return points: the window before a position, saved to RAM just before new tokens would overwrite it.

Layers with a memory of fixed size go on only from where they are, or from a return point. The next question often begins a little
before the end of the last one (the template's words that start an answer are not repeated), so the engine makes a stop there, `tail`
tokens before the end, and leaves one.

Programs begin every conversation with the same long instructions. Where those end shows only when a second conversation parts from the
first: if there is no way back to that place, it is read once more, and gets a return point this time (`shared`).

When the engine ends, the last conversations go to the SSD (disk.mojo), and the next engine finds them there.
"""

from std.collections import Set

from base.system import File, Writer
from memory.disk import Disk, LEAST_SAVED, Match, OVERLAP, SLOTS, back_to, common, write_all
from memory.layers import Layers, There, size

comptime TAIL = 4  # tokens that start an answer and may be missing or different later, for layers of a fixed size
comptime LEAST = 256  # a conversation that would lose fewer tokens than this is not worth a move


struct Point(Copyable, Movable):
    """The layers that do not remember everything, from position `first` to `end`, in RAM. Copies share what is saved, and have the same
    `number`."""

    var first: Int
    var end: Int
    var saved: List[There]
    var number: Int

    def __init__(out self, first: Int, end: Int, var saved: List[There], number: Int):
        self.first = first
        self.end = end
        self.saved = saved^
        self.number = number

    def back_to(self, position: Int, window: Int) -> Int:
        """The latest position up to `position` that these layers can go on from, or -1."""
        return back_to(self.first, self.end, position, window)


struct Kept(Copyable, Movable):
    """A whole conversation in RAM. `saved` are the layers that see everything."""

    var tokens: List[Int]
    var asked: Int  # where its last question ended
    var saved: List[There]
    var points: List[Point]

    def __init__(out self, var tokens: List[Int], asked: Int, var saved: List[There], var points: List[Point]):
        self.tokens = tokens^
        self.asked = asked
        self.saved = saved^
        self.points = points^


struct Found(Copyable, Movable):
    """Where the beginning of a question is: so many tokens, in the conversation `kept` (-1: the one in VRAM), with its return point
    `point` (-1: none is needed)."""

    var tokens: Int
    var kept: Int
    var point: Int

    def __init__(out self, tokens: Int, kept: Int, point: Int):
        self.tokens = tokens
        self.kept = kept
        self.point = point


struct Conversations(Movable):
    var layers: Layers
    var limit: Int  # bytes of RAM; 0 keeps nothing
    var tail: Int
    var sparse: Int  # long prompts get a return point every so many reads
    # The conversation in VRAM
    var held: List[Int]  # the tokens whose keys and values are there, from position 0 on
    var oldest: Int  # the first position that the layers with a window still have; those of a fixed size are at this one
    var asked: Int  # where the last question ended
    var shared: Int  # where this conversation parts from another one, if that needs a return point; else 0
    var wishes: List[Int]  # positions worth going back to
    var points: List[Point]  # its return points
    var marked: Int  # the position at `mark`
    # The others
    var kept: List[Kept]  # the last used at the end
    var numbers: Int  # return points so far
    var disk: Disk

    def __init__(out self, var layers: Layers, limit: Int, var disk: Disk):
        self.limit = limit
        self.tail = TAIL if layers.fixed and limit else 0
        var one_point = layers.bytes(layers.near, 0, layers.window)
        self.sparse = 1 + 32 * one_point // max(limit, 1)
        self.held = List[Int]()
        self.oldest = 0
        self.asked = 0
        self.shared = 0
        self.wishes = List[Int]()
        self.points = List[Point]()
        self.marked = 0
        self.kept = List[Kept]()
        self.numbers = 0
        self.layers = layers^
        self.disk = disk^

    # Room in RAM

    def used(self) -> Int:
        """Bytes in RAM. Return points that several conversations share count once."""
        var out = 0
        var seen = Set[Int]()
        for k in self.kept:
            out += size(k.saved)
            for p in k.points:
                if p.number not in seen:
                    seen.add(p.number)
                    out += size(p.saved)
        for p in self.points:
            if p.number not in seen:
                seen.add(p.number)
                out += size(p.saved)
        return out

    def make_room(mut self, new: Int) raises:
        """Forgets the conversations used longest ago, then return points that lie close together, until `new` bytes fit."""
        if self.used() + new <= self.limit:
            return
        self.layers.gpu.synchronize()  # copies may be under way
        while len(self.kept) and self.used() + new > self.limit:
            _ = self.kept.pop(0)
        while len(self.points) > 1 and self.used() + new > self.limit:
            var closest = 0
            var least = Int.max
            for i in range(len(self.points)):  # without this one, how far apart are its neighbours?
                var before = self.points[i - 1].end if i else 0
                var after = self.points[min(i + 1, len(self.points) - 1)].end
                if after - before < least:
                    closest = i
                    least = after - before
            _ = self.points.pop(closest)

    def forget(mut self) raises:
        """Everything in VRAM and RAM. What is on the SSD stays."""
        self.leave()
        self.kept.clear()

    def leave(mut self) raises:
        """Nothing is known any more of what is in VRAM: the next step begins at position 0."""
        self.layers.gpu.synchronize()
        self.held.clear()
        self.points.clear()
        self.wishes.clear()
        self.oldest = 0
        self.asked = 0
        self.shared = 0

    # Return points

    def can_return_to(self, position: Int) -> Bool:
        return max(position - self.layers.window, 0) >= self.oldest or not len(self.layers.near)

    def reaching(self, position: Int) -> Int:
        """Where a return point for `position` begins, as far as VRAM still has it."""
        return max(position - self.layers.window - OVERLAP, self.oldest, 0)

    def new_point(mut self, first: Int, end: Int) raises -> Point:
        self.numbers += 1
        return Point(first, end, self.layers.saved(self.layers.near, first, end), self.numbers)

    def last_points(self) -> List[Tuple[Int, Int]]:
        """What to save of the layers with a window, or of a fixed size, so that this conversation can go on later: from where, to where."""
        var out = List[Tuple[Int, Int]]()
        if not len(self.layers.near):
            return out^
        var n = len(self.held)
        var first = self.reaching(self.asked if self.asked <= n and self.can_return_to(self.asked) else n)
        var place = self.shared if self.shared <= n and self.can_return_to(self.shared) else 0
        for p in self.points:
            if p.back_to(place, self.layers.window) == place:
                place = 0
        if place and not self.layers.fixed and place < first + self.layers.window:
            out.append((self.reaching(place), place))
        out.append((first, n))
        return out^

    # Going back

    def find(self, ids: List[Int]) -> Found:
        """How many tokens at the beginning of `ids` need no reading, and where they are."""
        var best = Found(0, -1, -1)
        var most = len(ids) - 1  # the last token is always read, as it gives the next one
        var window = self.layers.window
        for i in range(len(self.kept), -1, -1):  # first the one in VRAM, then the others from the last on
            var now = i == len(self.kept)
            var number = -1 if now else i
            var same = min(common(self.held, ids) if now else common(self.kept[i].tokens, ids), most)
            if (now and self.can_return_to(same)) or not len(self.layers.near):
                if same > best.tokens:
                    best = Found(same, number, -1)
            for p in range(len(self.points) if now else len(self.kept[i].points)):
                var at = self.points[p].back_to(same, window) if now else self.kept[i].points[p].back_to(same, window)
                if at > best.tokens:
                    best = Found(at, number, p)
        return best^

    def recall(mut self, ids: List[Int]) raises -> Int:
        """Brings back what is known of `ids`, and returns how many tokens that is. The next step must start there."""
        var found = self.find(ids)
        var stored = self.disk.find(ids, self.layers.window, len(self.layers.near) > 0)
        var same = common(self.held, ids)
        var known = max(same, stored.same)  # so many tokens have been read before, whether there is a way back or not
        for k in self.kept:
            known = max(known, common(k.tokens, ids))
        known = min(known, len(ids) - 1)
        # what a model thought is left out of its next question: such an end is not worth keeping, another conversation is
        var worth_keeping = len(self.held) - same >= LEAST and same < self.asked - OVERLAP
        var from_disk = stored.at >= max(found.tokens + LEAST, LEAST_SAVED)
        if from_disk:
            if worth_keeping:
                self.keep()
                worth_keeping = False
            from_disk = self.load(stored)
            if not from_disk:
                found = self.find(ids)  # what was in VRAM is gone
        var at = stored.at
        if not from_disk:
            at = found.tokens
            self.bring_back(found, worth_keeping)
        if self.limit and known >= at + LEAST:
            self.shared = min(known, len(ids) - self.tail)
        else:  # the next question may write the last one's end differently: then a little before that is right
            self.shared = 0 if from_disk or found.kept >= 0 else min(self.shared, at)
        self.asked = len(ids)
        return at

    def bring_back(mut self, found: Found, keep_this: Bool) raises:
        """Makes `found` the conversation in VRAM. `keep_this`: the one that is there goes to RAM first."""
        var at = found.tokens
        var kept = self.kept[found.kept].copy() if found.kept >= 0 else Kept([], 0, [], [])  # copies: `keep` may move or forget them
        var point = Point(0, 0, [], -1)
        if found.point >= 0:
            point = kept.points[found.point].copy() if found.kept >= 0 else self.points[found.point].copy()
        if keep_this:
            self.keep()
        if found.kept >= 0:
            for i in range(len(self.layers.far)):
                self.layers.copy(self.layers.far[i], 0, at, kept.saved[i], back=True)
            self.held = List[Int](kept.tokens[:at])
            self.points = kept.points.copy()
            self.wishes.clear()
            # it is now the last one used
            var rest = List[Kept]()
            for k in self.kept:
                if len(k.tokens) != len(kept.tokens) or common(k.tokens, kept.tokens) != len(k.tokens):
                    rest.append(k.copy())
            rest.append(kept.copy())
            self.kept = rest^
        if found.point >= 0:
            self.return_to(at, point.first, point.saved)
        self.layers.gpu.synchronize()  # `kept` and `point` may be the last to hold what is being copied
        _ = kept^
        _ = point^

    def return_to(mut self, at: Int, first: Int, saved: List[There]) raises:
        """Puts the layers that do not remember everything back to position `at`. `saved` begins at `first`."""
        var begin = max(at - self.layers.window, 0)
        for i in range(len(self.layers.near)):
            self.layers.copy(self.layers.near[i], begin, at, saved[i], begin - first, back=True)
        self.oldest = begin if not self.layers.fixed else at

    def keep(mut self) raises:
        """Saves the conversation in VRAM to RAM."""
        var n = len(self.held)
        var new = self.last_points()
        var bytes = self.layers.bytes(self.layers.far, 0, n)
        for p in new:
            bytes += self.layers.bytes(self.layers.near, p[0], p[1])
        if bytes > self.limit:
            return
        var others = List[Kept]()  # without older states of the same one
        for k in self.kept:
            if common(k.tokens, self.held) < len(k.tokens):
                others.append(k.copy())
        self.kept = others^
        self.make_room(bytes)
        var points = self.points.copy()
        for p in new:
            points.append(self.new_point(p[0], p[1]))
        self.kept.append(Kept(self.held.copy(), self.asked, self.layers.saved(self.layers.far, 0, n), points^))

    # The SSD

    def load(mut self, stored: Match) raises -> Bool:
        """Makes a conversation from the SSD the one in VRAM. If that fails, there is none."""
        self.leave()
        var about = self.disk.files[stored.file].copy()
        var n = len(about.tokens)
        try:
            var f = File(self.disk.path(about.slot))
            var place = about.data
            var all = self.layers.bytes(self.layers.far, 0, n)
            for p in range(len(about.firsts)):
                all += self.layers.bytes(self.layers.near, about.firsts[p], about.ends[p])
            if place + all != f.size():
                raise Error("its size does not fit its content")
            for l in self.layers.far:
                var bytes = self.layers.bytes(l, 0, n)
                var buffer = self.layers.gpu.enqueue_create_host_buffer[DType.uint8](bytes)
                if not f.read(Int(buffer.unsafe_ptr()), bytes, place):
                    raise Error("cannot be read")
                place += bytes
                self.layers.copy(l, 0, stored.at, buffer, back=True)
                self.layers.gpu.synchronize()
                _ = buffer^
            for p in range(len(about.firsts)):
                var first = about.firsts[p]
                var bytes = self.layers.bytes(self.layers.near, first, about.ends[p])
                var fits = self.used() + bytes <= self.limit and back_to(first, about.ends[p], stored.at, self.layers.window) >= 0
                if fits or p == stored.point:
                    var saved = List[There]()
                    var at = place
                    for l in self.layers.near:
                        var some = self.layers.bytes(l, first, about.ends[p])
                        saved.append(self.layers.gpu.enqueue_create_host_buffer[DType.uint8](some))
                        if not f.read(Int(saved[len(saved) - 1].unsafe_ptr()), some, at):
                            raise Error("cannot be read")
                        at += some
                    if p == stored.point:
                        self.return_to(stored.at, first, saved)
                        self.layers.gpu.synchronize()
                    if fits:
                        self.numbers += 1
                        self.points.append(Point(first, about.ends[p], saved^, self.numbers))
                place += bytes
        except problem:
            print("a conversation on the SSD cannot be used:", problem, flush=True)
            self.leave()
            return False
        self.held = List[Int](about.tokens[: stored.at])
        return True

    def store(mut self) raises -> Int:
        """Writes the last conversations to the SSD, this one first. How many are new there."""
        if not self.disk.folder:
            return 0
        self.layers.gpu.synchronize()
        var written = 0
        var taken = List[Int]()
        if len(self.held) >= LEAST_SAVED:
            var place = self.disk.slot_for(self.held, taken)
            taken.append(place[0])
            if place[1]:
                var points = self.points.copy()
                for p in self.last_points():
                    points.append(self.new_point(p[0], p[1]))
                self.write(place[0], Kept(self.held.copy(), self.asked, [], points^))
                written += 1
        for i in range(len(self.kept) - 1, -1, -1):
            if len(taken) == SLOTS:
                break
            var k = self.kept[i].copy()
            if len(k.tokens) < LEAST_SAVED or common(k.tokens, self.held) >= k.asked - OVERLAP:
                continue  # an earlier state of the one in VRAM
            var place = self.disk.slot_for(k.tokens, taken)
            taken.append(place[0])
            if place[1]:
                self.write(place[0], k)
                written += 1
        return written

    def write(self, slot: Int, k: Kept) raises:
        """`k` without `saved` is the conversation in VRAM."""
        var n = len(k.tokens)
        var firsts = List[Int]()
        var ends = List[Int]()
        var bytes = self.layers.bytes(self.layers.far, 0, n)
        for p in k.points:
            firsts.append(p.first)
            ends.append(p.end)
            bytes += self.layers.bytes(self.layers.near, p.first, p.end)

        def layers(mut w: Writer) raises {imm}:
            write_all(w, k.saved)
            if not len(k.saved):
                for l in self.layers.far:
                    var one = self.layers.saved([l], 0, n)  # one at a time: there may not be RAM for all
                    self.layers.gpu.synchronize()
                    write_all(w, one)
            for p in k.points:
                for i in range(len(self.layers.near)):
                    self.layers.write(w, self.layers.near[i], p.first, p.end, p.saved[i])

        self.layers.gpu.synchronize()
        self.disk.write(slot, k.tokens, k.asked, firsts, ends, bytes, layers)

    # While the engine reads and writes

    def wish(mut self, position: Int):
        """`position` is one that a later question may go back to."""
        if position not in self.wishes:
            self.wishes.append(position)

    def overwrite(mut self, start: Int, end: Int) raises:
        """Called before the positions from `start` to `end` are written."""
        if self.layers.fixed and start != 0 and start != self.oldest:
            raise Error("the model's memory is at token ", self.oldest, " and cannot go on from ", start)
        if start == 0:
            self.oldest = 0
        if len(self.held) > start:
            self.held.shrink(start)
        var points = List[Point]()
        for p in self.points:
            if start and p.back_to(start, self.layers.window) >= 0:
                points.append(Point(p.first, min(p.end, start), p.saved.copy(), p.number))
        self.points = points^
        var oldest = max(self.oldest, end - self.layers.circle) if len(self.layers.near) else 0
        var wishes = List[Int]()
        sort(self.wishes)
        for p in self.wishes.copy():
            if p > start:
                continue
            if max(p - self.layers.window - OVERLAP, 0) >= oldest:
                wishes.append(p)
            elif p and self.limit and self.can_return_to(p):
                var first = self.reaching(p)
                self.make_room(self.layers.bytes(self.layers.near, first, p))
                self.points.append(self.new_point(first, p))
        self.wishes = wishes^
        self.oldest = oldest

    # Trying tokens that may turn out wrong

    def mark(mut self) raises:
        self.layers.mark()
        self.marked = len(self.held)

    def take_back(mut self, right: Int) raises -> Int:
        """Of the tokens since `mark` only the first `right` were right. Returns how many of those must be read again."""
        if self.layers.fixed:
            self.layers.back_to_mark()
            self.oldest = self.marked
            self.held.shrink(self.marked)
            return right
        self.held.shrink(self.marked + right)
        return 0
