"""Conversations that make way for another one go to RAM, and come back from there instead of being read again.

A token's keys and values depend only on the tokens up to it, so whatever two conversations have in common needs reading once. Moving
8,000 tokens takes about 15 ms, reading them again more than a second.

One conversation is in VRAM (vram.mojo), others are in RAM (ram.mojo). When nobody asks for a while, and when the engine ends, the last ones
go to the SSD (stored.mojo, disk.mojo), and the next engine finds them there. Where a conversation can go on is decided in plan/places.mojo.
"""

from base.system import MIB
from memory.disk import Disk, LEAST_SAVED, SLOTS
from memory.layers import Layers
from memory.ram import Ram, STAYS
from memory.stored import load, store
from memory.vram import Saved, Vram
from plan.budget import reads_between_points
from plan.places import Found, LEAST, Point, TAIL, common


comptime LONG = 8000  # tokens of a conversation that should have room in RAM
comptime WORTH_IT = 64 * MIB  # a smaller growth helps nobody, and every one is said


struct Conversations(Movable):
    var vram: Vram
    var ram: Ram
    var disk: Disk
    var tail: Int  # the last tokens of a question that are read apart
    var sparse: Int  # long prompts get a return point every so many reads

    def __init__(out self, var layers: Layers, limit: Int, var disk: Disk):
        self.tail = 0
        self.sparse = 1
        self.vram = Vram(layers^)
        self.ram = Ram(limit)
        self.disk = disk^
        self.set_limit(limit)

    def set_limit(mut self, limit: Int):
        """How many bytes of RAM conversations may take, and all that follows from it."""
        ref shapes = self.vram.layers.shapes
        self.ram.limit = limit
        self.tail = TAIL if shapes.fixed and limit else 0
        self.sparse = reads_between_points(shapes, limit)

    def grow(mut self, limit: Int) -> Bool:
        """Takes this limit if it is higher than the one so far by enough, and says whether it is."""
        if limit < self.ram.limit + WORTH_IT:
            return False
        self.set_limit(limit)
        return True

    def forgets(self, length: Int) -> Bool:
        """Whether not even one long conversation has room in RAM, where one can have `length` tokens. It takes the return point at its end, and
        beside memories of fixed size the one for its next question."""
        ref shapes = self.vram.layers.shapes
        return shapes.far_bytes(min(length, LONG)) + (2 if shapes.fixed else 1) * shapes.one_point() > self.ram.limit

    def used(self) -> Int:
        """Bytes in RAM."""
        return self.ram.used(self.vram)

    def forget(mut self) raises:
        """Everything in VRAM and RAM. What is on the SSD stays."""
        self.vram.leave()
        self.ram.kept.clear()

    def store(mut self, most: Int = SLOTS) raises -> Int:
        """Writes up to `most` conversations to the SSD that are new there, and returns how many that were."""
        return store(self.vram, self.ram, self.disk, most)

    # Taking turns

    def pause(mut self, other: Int = 0) raises -> Bool:
        """Puts the conversation in VRAM away for a while, so that another one can go on. False if there is too little RAM for both: it stays.
        `other`: the tokens of the other one's question, if that has not begun yet. Those put away go on in the same order (`resume`)."""
        if not self.ram.make_room_for_both(self.vram, other):
            return False
        self.ram.keep_waiting(self.vram)
        self.vram.leave()
        return True

    def resume(mut self, ids: List[Int], asked: Int) raises -> Int:
        """`recall` for the one that was put away first. Its question has the first `asked` tokens."""
        var began = self.ram.next_goes_on()
        var at = self.recall(ids)
        self.vram.now.asked = asked
        self.vram.now.began = began
        return at

    # Going back

    def recall(mut self, ids: List[Int]) raises -> Int:
        """Brings back what is known of `ids`, and returns how many tokens that is. The next step must start there."""
        ref shapes = self.vram.layers.shapes
        var found = self.vram.now.find(self.ram.kept, ids)
        var stored = self.disk.find(ids, shapes.window, len(shapes.near) > 0)
        var same = common(self.vram.now.held, ids)
        var known = max(same, stored.same)  # so many tokens have been read before, whether there is a way back or not
        for k in self.ram.kept:
            known = max(known, common(k.tokens, ids))
        known = min(known, len(ids) - 1)
        var worth_keeping = self.vram.now.is_worth_keeping(same)
        var from_disk = stored.at >= max(found.tokens + LEAST, LEAST_SAVED)
        if from_disk:
            if worth_keeping:
                _ = self.ram.keep(self.vram)
                worth_keeping = False
            from_disk = load(self.vram, self.ram, self.disk, stored)
            if not from_disk:
                found = self.vram.now.find(self.ram.kept, ids)  # what was in VRAM is gone
        var at = stored.at
        if not from_disk:
            at = found.tokens
            self.bring_back(found, worth_keeping)
        self.vram.now.ask(len(ids), at, known if self.ram.limit else 0, from_disk or found.kept >= 0, self.tail)
        return at

    def bring_back(mut self, found: Found, keep_this: Bool) raises:
        """Makes `found` the conversation in VRAM. `keep_this`: the one that is there goes to RAM first, if it has room."""
        var at = found.tokens
        if found.kept < 0:
            if found.point >= 0:
                var point = self.vram.now.points[found.point].copy()  # a copy: `keep` may forget it
                if keep_this:
                    _ = self.ram.keep(self.vram)
                self.vram.return_to(at, point.first, point.saved)
                self.vram.layers.gpu.synchronize()
                _ = point^
            elif keep_this:
                _ = self.ram.keep(self.vram)
                self.vram.layers.gpu.synchronize()
            return
        var has_room = True
        var place = found.kept
        var waits = self.ram.kept[place].waits
        if keep_this:
            self.ram.kept[place].waits = STAYS  # nor may `keep` forget this one
            try:
                has_room = self.ram.keep(self.vram)
            finally:
                place = 0
                while self.ram.kept[place].waits != STAYS:
                    place += 1
                self.ram.kept[place].waits = waits
        var talk = self.ram.kept.pop(place)
        var back = List[Point[Saved]]()
        if found.point >= 0:
            back.append(talk.points[found.point].copy())  # `change_places` may forget it
        # Else it need not stay in RAM, as it is in VRAM then
        var stays = has_room or waits != 0 or not self.ram.change_places(self.vram, talk, at, found.point)
        if stays:
            self.vram.bring(talk, at)
        if found.point >= 0:
            self.vram.return_to(at, back[0].first, back[0].saved)
        self.vram.layers.gpu.synchronize()
        _ = back^
        if stays:
            if len(talk.tokens) - at < LEAST:
                self.ram.kept.insert(0, talk^)  # the first to go: nearly all of it is in VRAM, too
            else:
                self.ram.kept.append(talk^)  # the last one used

    # While the engine reads and writes

    def piece(mut self, at: Int, begun: Int, n: Int, most: Int, pieces: Int) -> Int:
        """Of a conversation of `n` tokens, those before `begun` were known and those before `at` have been read, in so many `pieces`. Up to
        where the next piece goes: so that there can be return points where a later conversation may go on."""
        ref now = self.vram.now
        var stop = self.stop(begun, n)
        var end = min(at + most, n)
        if at < stop:
            end = min(end, stop)
        if at < now.shared:
            end = min(end, now.shared)
        if at > begun and (pieces % self.sparse == 0 or at == stop):
            now.wish(at)
        return end

    def piece_read(mut self, end: Int, begun: Int, n: Int):
        """After it."""
        if end == n:
            self.vram.now.wish(self.stop(begun, n))
        if end == self.vram.now.shared:
            self.vram.now.wish(end)

    def stop(self, begun: Int, n: Int) -> Int:
        """The last few tokens are read apart, if the next question may go back to where they begin."""
        return max(n - self.tail, begun)

    def overwrite(mut self, start: Int, end: Int) raises:
        """Called before the positions from `start` to `end` are written."""
        for place in self.vram.now.overwrite(start, end):
            if self.ram.limit:
                self.ram.make_room(self.vram, self.vram.layers.shapes.point_bytes(place[0], place[1]))
                self.vram.now.points.append(self.vram.new_point(place[0], place[1]))

    def held(self) -> ref[self.vram.now.held] List[Int]:
        """The tokens that are in VRAM."""
        return self.vram.now.held

    def written(mut self, ids: Span[Int, _], start: Int):
        """After `overwrite`: these tokens are there now. If there is a gap before them, what comes after it cannot be reused."""
        if len(self.vram.now.held) == start:
            self.vram.now.held.extend(ids)

    # Trying tokens that may turn out wrong

    def can_undo_for_free(self) -> Bool:
        return not self.vram.layers.shapes.fixed

    def mark(mut self) raises:
        self.vram.mark()

    def take_back(mut self, right: Int) raises -> Int:
        """Of the tokens since `mark` only the first `right` were right. Returns how many of those must be read again."""
        return self.vram.take_back(right)
