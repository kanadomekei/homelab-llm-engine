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

    def __init__(out self, limit: Int):
        self.limit = limit
        self.kept = List[Kept[Saved]]()

    def used(self, vram: Vram) -> Int:
        """Bytes, with the return points of the conversation in VRAM. Those that several conversations share count once."""
        var out = 0
        var seen = Set[Int]()
        for k in self.kept:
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
        """Forgets the conversations used longest ago, then return points that lie close together, until `new` bytes fit."""
        if self.used(vram) + new <= self.limit:
            return
        vram.layers.gpu.synchronize()  # copies may be under way
        while len(self.kept) and self.used(vram) + new > self.limit:
            _ = self.kept.pop(0)
        while len(vram.now.points) > 1 and self.used(vram) + new > self.limit:
            _ = vram.now.points.pop(vram.now.closest_point())

    def needs(self, vram: Vram) -> Int:
        """Bytes, to save the conversation in VRAM."""
        ref layers = vram.layers
        var bytes = layers.bytes(layers.far, 0, len(vram.now.held))
        for place in vram.now.last_points():
            bytes += layers.bytes(layers.near, place[0], place[1])
        return bytes

    def keep(mut self, mut vram: Vram, beside: Int = 0) raises:
        """Saves the conversation in VRAM, in the place of its older states. `beside`: bytes that somebody else will add right after it."""
        var n = len(vram.now.held)
        var bytes = self.needs(vram)
        if bytes > self.limit:
            return
        for i in range(len(self.kept) - 1, -1, -1):
            if common(self.kept[i].tokens, vram.now.held) == len(self.kept[i].tokens):
                _ = self.kept.pop(i)
        self.make_room(vram, bytes + beside)
        var points = vram.points()
        self.kept.append(Kept[Saved](vram.now.held.copy(), vram.now.asked, vram.layers.saved(vram.layers.far, 0, n), points^))
