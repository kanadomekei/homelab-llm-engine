"""Conversations that make way for another one go to RAM, and come back from there instead of being read again.

A token's keys and values depend only on the tokens up to it, so whatever two conversations have in common needs reading once. Moving
8,000 tokens takes about 15 ms, reading them again more than a second.

Where a conversation can go on is decided in places.mojo.

When nobody asks for a while, and when the engine ends, the last conversations go to the SSD (disk.mojo), and the next engine finds them there.
"""

from std.collections import Set

from base.system import File, Writer
from memory.disk import Disk, LEAST_SAVED, Match, SLOTS, write_all
from memory.layers import Layers, There, size
from memory.places import Found, Kept, LEAST, Now, OVERLAP, Point, TAIL, back_to, common


struct Conversations(Movable):
    var layers: Layers
    var limit: Int  # bytes of RAM; 0 keeps nothing
    var tail: Int
    var sparse: Int  # long prompts get a return point every so many reads
    var now: Now  # the conversation in VRAM
    var marked: Int  # its length at `mark`
    var kept: List[Kept]  # the others; the last used at the end
    var numbers: Int  # return points and kept conversations so far
    var disk: Disk

    def __init__(out self, var layers: Layers, limit: Int, var disk: Disk):
        self.limit = limit
        self.tail = TAIL if layers.fixed and limit else 0
        var one_point = layers.bytes(layers.near, 0, layers.window)
        self.sparse = 1 + 32 * one_point // max(limit, 1)
        self.now = Now(partly=len(layers.near) > 0, fixed=layers.fixed, window=layers.window, circle=layers.circle)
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
        for p in self.now.points:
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
        while len(self.now.points) > 1 and self.used() + new > self.limit:
            _ = self.now.points.pop(self.now.closest_point())

    def forget(mut self) raises:
        """Everything in VRAM and RAM. What is on the SSD stays."""
        self.leave()
        self.kept.clear()

    def leave(mut self) raises:
        """Nothing is known any more of what is in VRAM: the next step begins at position 0."""
        self.layers.gpu.synchronize()
        self.now.clear()

    def new_point(mut self, first: Int, end: Int) raises -> Point:
        self.numbers += 1
        return Point(first, end, self.layers.saved(self.layers.near, first, end), self.numbers)

    # Going back

    def recall(mut self, ids: List[Int]) raises -> Int:
        """Brings back what is known of `ids`, and returns how many tokens that is. The next step must start there."""
        var found = self.now.find(self.kept, ids)
        var stored = self.disk.find(ids, self.layers.window, len(self.layers.near) > 0)
        var same = common(self.now.held, ids)
        var known = max(same, stored.same)  # so many tokens have been read before, whether there is a way back or not
        for k in self.kept:
            known = max(known, common(k.tokens, ids))
        known = min(known, len(ids) - 1)
        var worth_keeping = self.now.is_worth_keeping(same)
        var from_disk = stored.at >= max(found.tokens + LEAST, LEAST_SAVED)
        if from_disk:
            if worth_keeping:
                self.keep()
                worth_keeping = False
            from_disk = self.load(stored)
            if not from_disk:
                found = self.now.find(self.kept, ids)  # what was in VRAM is gone
        var at = stored.at
        if not from_disk:
            at = found.tokens
            self.bring_back(found, worth_keeping)
        self.now.ask(len(ids), at, known if self.limit else 0, from_disk or found.kept >= 0, self.tail)
        return at

    def bring_back(mut self, found: Found, keep_this: Bool) raises:
        """Makes `found` the conversation in VRAM. `keep_this`: the one that is there goes to RAM first."""
        var at = found.tokens
        var kept = self.kept[found.kept].copy() if found.kept >= 0 else Kept([], 0, [], [])  # copies: `keep` may move or forget them
        var point = Point(0, 0, [], -1)
        if found.point >= 0:
            point = kept.points[found.point].copy() if found.kept >= 0 else self.now.points[found.point].copy()
        if keep_this:
            self.keep()
        if found.kept >= 0:
            for i in range(len(self.layers.far)):
                self.layers.copy(self.layers.far[i], 0, at, kept.saved[i], back=True)
            self.now.held = List[Int](kept.tokens[:at])
            self.now.points = kept.points.copy()
            self.now.wishes.clear()
            # it is now the last one used
            var rest = List[Kept]()
            for k in self.kept:
                if k.number != kept.number:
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
        self.now.oldest = begin if not self.layers.fixed else at

    def keep(mut self) raises:
        """Saves the conversation in VRAM to RAM."""
        var n = len(self.now.held)
        var new = self.now.last_points()
        var bytes = self.layers.bytes(self.layers.far, 0, n)
        for p in new:
            bytes += self.layers.bytes(self.layers.near, p[0], p[1])
        if bytes > self.limit:
            return
        var others = List[Kept]()  # without older states of the same one
        for k in self.kept:
            if common(k.tokens, self.now.held) < len(k.tokens):
                others.append(k.copy())
        self.kept = others^
        self.make_room(bytes)
        var points = self.now.points.copy()
        for p in new:
            points.append(self.new_point(p[0], p[1]))
        self.numbers += 1
        self.kept.append(Kept(self.now.held.copy(), self.now.asked, self.layers.saved(self.layers.far, 0, n), points^, self.numbers))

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
                        self.now.points.append(Point(first, about.ends[p], saved^, self.numbers))
                place += bytes
        except problem:
            print("a conversation on the SSD cannot be used:", problem, flush=True)
            self.leave()
            return False
        self.now.held = List[Int](about.tokens[: stored.at])
        return True

    def store(mut self, most: Int = SLOTS) raises -> Int:
        """Writes the last conversations to the SSD, this one first, but no more than `most` that are new there. How many that were."""
        if not self.disk.folder:
            return 0
        self.layers.gpu.synchronize()
        var written = 0
        var taken = List[Int]()
        if len(self.now.held) >= LEAST_SAVED:
            var place = self.disk.slot_for(self.now.held, taken)
            taken.append(place[0])
            if place[1]:
                var points = self.now.points.copy()
                for p in self.now.last_points():
                    points.append(self.new_point(p[0], p[1]))
                self.write(place[0], Kept(self.now.held.copy(), self.now.asked, [], points^), from_vram=True)
                written += 1
        for i in range(len(self.kept) - 1, -1, -1):
            if len(taken) == SLOTS or written >= most:
                break
            var k = self.kept[i].copy()
            if len(k.tokens) < LEAST_SAVED or common(k.tokens, self.now.held) >= k.asked - OVERLAP:
                continue  # an earlier state of the one in VRAM
            var place = self.disk.slot_for(k.tokens, taken)
            taken.append(place[0])
            if place[1]:
                self.write(place[0], k)
                written += 1
        return written

    def write(mut self, slot: Int, k: Kept, from_vram: Bool = False) raises:
        """`from_vram`: `k` is the conversation there, and has no `saved`."""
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
            if from_vram:
                for l in self.layers.far:
                    var one = self.layers.saved([l], 0, n)  # one at a time: there may not be RAM for all
                    self.layers.gpu.synchronize()
                    write_all(w, one)
            for p in k.points:
                for i in range(len(self.layers.near)):
                    self.layers.write(w, self.layers.near[i], p.first, p.end, p.saved[i])

        self.layers.gpu.synchronize()
        self.disk.write(slot, k.tokens, k.asked, firsts, ends, bytes, layers)
        self.disk.look_at(slot)

    # While the engine reads and writes

    def piece(mut self, at: Int, begun: Int, n: Int, most: Int, pieces: Int) -> Int:
        """Of a conversation of `n` tokens, those before `begun` were known and those before `at` have been read, in so many `pieces`. Up to
        where the next piece goes: so that there can be return points where a later conversation may go on."""
        var stop = self.stop(begun, n)
        var end = min(at + most, n)
        if at < stop:
            end = min(end, stop)
        if at < self.now.shared:
            end = min(end, self.now.shared)
        if at > begun and (pieces % self.sparse == 0 or at == stop):
            self.now.wish(at)
        return end

    def piece_read(mut self, end: Int, begun: Int, n: Int):
        """After it."""
        if end == n:
            self.now.wish(self.stop(begun, n))
        if end == self.now.shared:
            self.now.wish(end)

    def stop(self, begun: Int, n: Int) -> Int:
        """The last few tokens are read apart, if the next question may go back to where they begin."""
        return max(n - self.tail, begun)

    def overwrite(mut self, start: Int, end: Int) raises:
        """Called before the positions from `start` to `end` are written."""
        for place in self.now.overwrite(start, end):
            if self.limit:
                self.make_room(self.layers.bytes(self.layers.near, place[0], place[1]))
                self.now.points.append(self.new_point(place[0], place[1]))

    # Trying tokens that may turn out wrong

    def mark(mut self) raises:
        self.layers.mark()
        self.marked = len(self.now.held)

    def take_back(mut self, right: Int) raises -> Int:
        """Of the tokens since `mark` only the first `right` were right. Returns how many of those must be read again."""
        if self.layers.fixed:
            self.layers.back_to_mark()
            self.now.oldest = self.marked
            self.now.held.shrink(self.marked)
            return right
        self.now.held.shrink(self.marked + right)
        return 0
