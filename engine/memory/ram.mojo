"""The conversations in RAM, and how much of it they may take."""

from std.collections import Set

from memory.layers import size
from memory.places import Kept, common
from memory.vram import Saved, Vram


def size_of(talk: Kept[Saved]) -> Int:
    var out = size(talk.saved)
    for p in talk.points:
        out += size(p.saved)
    return out


struct Ram(Movable):
    var limit: Int  # bytes; 0 keeps nothing
    var kept: List[Kept[Saved]]  # the last used at the end
    var pauses: Int  # so far

    def __init__(out self, limit: Int):
        self.limit = limit
        self.kept = List[Kept[Saved]]()
        self.pauses = 0

    def used(self, vram: Vram, waiting: Bool = False) -> Int:
        """Bytes, with the return points of the conversation in VRAM. Those that several conversations share count once. `waiting`: only what
        `make_room` does not forget, and these points."""
        var out = 0
        var seen = Set[Int]()
        for k in self.kept:
            if waiting and not k.waits:
                continue
            out += size(k.saved)
            for p in k.points:
                if p.number not in seen:
                    seen.add(p.number)
                    out += size(p.saved)
        for p in vram.now.points:
            if p.number not in seen:
                seen.add(p.number)
                out += size(p.saved)
        return out

    def make_room(mut self, mut vram: Vram, new: Int) raises:
        """Forgets the conversations used longest ago, then return points that lie close together, until `new` bytes fit. One whose answer
        goes on later stays: else two could throw out each other for ever."""
        if self.used(vram) + new <= self.limit:
            return
        vram.layers.gpu.synchronize()  # copies may be under way
        var i = 0
        while i < len(self.kept) and self.used(vram) + new > self.limit:
            if self.kept[i].waits:
                i += 1
            else:
                _ = self.kept.pop(i)
        while len(vram.now.points) > 1 and self.used(vram) + new > self.limit:
            _ = vram.now.points.pop(vram.now.closest_point())

    def needs(self, vram: Vram) -> Int:
        """Bytes, to save the conversation in VRAM."""
        ref layers = vram.layers
        var bytes = layers.bytes(layers.far, 0, len(vram.now.held))
        for place in vram.now.last_points():
            bytes += layers.bytes(layers.near, place[0], place[1])
        return bytes

    def has_room_for_both(self, vram: Vram, other: Int) -> Bool:
        """Whether the conversation in VRAM can wait here with all its return points, beside those that wait already and one of `other` tokens
        that has not begun (0: there is none). While that one is read it needs two return points."""
        ref layers = vram.layers
        var bytes = self.used(vram, waiting=True) + self.needs(vram)
        if other:
            bytes += layers.bytes(layers.far, 0, other) + 2 * layers.one_point()
        return bytes <= self.limit

    def make_room_for_both(mut self, mut vram: Vram, other: Int) raises -> Bool:
        """Until `has_room_for_both`, forgets return points of the conversation in VRAM: a long one has many, and goes on without them. The one
        for its next question stays. If that is not enough all stay, and it is False."""
        if self.has_room_for_both(vram, other):
            return True
        var all = vram.now.points.copy()
        while not self.has_room_for_both(vram, other):
            var i = vram.now.closest_point(but=vram.now.next_goes_back_to())
            if i < 0:
                vram.now.points = all^
                return False
            _ = vram.now.points.pop(i)
        vram.layers.gpu.synchronize()  # copies may be under way
        _ = all^
        return True

    def keep_waiting(mut self, mut vram: Vram) raises:
        """`keep`, for one that goes on later. After `make_room_for_both`."""
        self.keep(vram)
        self.pauses += 1
        self.kept[len(self.kept) - 1].waits = self.pauses

    def next_goes_on(mut self):
        """The one that has waited longest need not wait any more."""
        var first = -1
        for i in range(len(self.kept)):
            if self.kept[i].waits and (first < 0 or self.kept[i].waits < self.kept[first].waits):
                first = i
        if first >= 0:
            self.kept[first].waits = 0

    def keep(mut self, mut vram: Vram, beside: Int = 0) raises:
        """Saves the conversation in VRAM, in the place of its older states. `beside`: bytes that somebody else will add right after it."""
        var n = len(vram.now.held)
        var bytes = self.needs(vram)
        if bytes > self.limit:
            return
        for i in range(len(self.kept) - 1, -1, -1):
            if not self.kept[i].waits and common(self.kept[i].tokens, vram.now.held) == len(self.kept[i].tokens):
                _ = self.kept.pop(i)
        self.make_room(vram, bytes + beside)
        var points = vram.points()
        self.kept.append(Kept[Saved](vram.now.held.copy(), vram.now.asked, vram.layers.saved(vram.layers.far, 0, n), points^))
