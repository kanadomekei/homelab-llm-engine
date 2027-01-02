"""The conversations in RAM, and how much of it they may take.

The limit holds all the time, with the return points of the conversation in VRAM, as long as there is room for one of those. With less, one
is kept all the same: a model with a memory of fixed size would read every question from the beginning without it. While two conversations
change places, one layer is there twice.
"""

from std.collections import Set

from memory.layers import size
from memory.vram import Saved, Vram
from plan.places import FEW, Kept, LEAST, OVERLAP, Point, best_points, common
from plan.shapes import Shapes

comptime STAYS = -1  # instead of a number in `waits`: this one is needed right now


def full_point(shapes: Shapes) -> Int:
    """Bytes of a return point that reaches back as far as they do."""
    return shapes.point_bytes(0, shapes.window + shapes.before_point + OVERLAP)


def one_less(k: Kept[Saved], window: Int) -> List[Point[Saved]]:
    """Its return points without the one that is missed least, as long as there are more than a few."""
    var parts = [k.shared] if k.shared else List[Int]()
    var out = List[Point[Saved]]()
    for i in best_points(k, parts, window, most=max(len(k.points) - 1, FEW)):
        out.append(k.points[i].copy())
    return out^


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

    def make_room(mut self, mut vram: Vram, new: Int, goes_on: Bool = False) raises:
        """Forgets until `new` bytes fit, first what is missed least: what is in VRAM, too; return points beyond a few; the conversations used
        longest ago; the last return points of the one in VRAM. One whose answer goes on later stays as it is: else two could throw out each
        other for ever. `goes_on`: the point for the next question stays, too."""
        if self.used(vram) + new <= self.limit:
            return
        vram.layers.gpu.synchronize()  # copies may be under way
        var i = 0
        while i < len(self.kept) and self.used(vram) + new > self.limit:
            ref k = self.kept[i]
            if not k.waits and len(k.tokens) - common(k.tokens, vram.now.held) < LEAST:
                _ = self.kept.pop(i)
            else:
                i += 1
        for i in range(len(self.kept)):
            while not self.kept[i].waits and self.used(vram) + new > self.limit:
                var fewer = one_less(self.kept[i], vram.layers.shapes.window)
                if len(fewer) == len(self.kept[i].points):
                    break
                self.kept[i].points = fewer^
        while self.used(vram) + new > self.limit:
            var fewer = one_less(vram.kept([], vram.now.points.copy()), vram.layers.shapes.window)
            if len(fewer) == len(vram.now.points):
                break
            vram.now.points = fewer^
        i = 0
        while i < len(self.kept) and self.used(vram) + new > self.limit:
            if self.kept[i].waits:
                i += 1
            else:
                _ = self.kept.pop(i)
        self.thin_out(vram, new, goes_on)

    def thin_out(self, mut vram: Vram, new: Int = 0, goes_on: Bool = False) raises:
        """The last part of `make_room`. No copies may be under way."""
        while self.used(vram) + new > self.limit:
            var i = vram.now.closest_point(but=vram.now.next_goes_back_to() if goes_on else -1)
            if i < 0:
                return
            _ = vram.now.points.pop(i)

    def can_keep(self, mut vram: Vram, beside: Int = 0) -> Bool:
        """Whether `make_room` can make enough for the conversation in VRAM and `beside` more bytes."""
        var bytes = self.needs(vram) + beside
        var all = vram.now.points.copy()
        var next_one = vram.now.next_goes_back_to()
        vram.now.points.clear()
        if next_one >= 0:
            vram.now.points.append(all[next_one].copy())
        bytes += self.used(vram, waiting=True)
        vram.now.points = all^
        return bytes <= self.limit

    def needs(self, vram: Vram) -> Int:
        """Bytes, to save the conversation in VRAM, besides the return points that it has."""
        ref shapes = vram.layers.shapes
        var bytes = shapes.far_bytes(len(vram.now.held))
        for place in vram.now.last_points():
            bytes += shapes.point_bytes(place[0], place[1])
        return bytes

    def has_room_for_both(self, vram: Vram, other: Int) -> Bool:
        """Whether the conversation in VRAM can wait here with all its return points, beside those that wait already and one of `other` tokens
        that has not begun (0: there is none). While that one is read it needs two return points."""
        ref shapes = vram.layers.shapes
        var bytes = self.used(vram, waiting=True) + self.needs(vram)
        if other:
            bytes += shapes.far_bytes(other) + 2 * shapes.one_point()
        elif not shapes.fixed:  # one that waits since the beginning of its question may have a smaller point than it will need
            bytes += full_point(shapes)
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
        if not self.keep(vram):
            raise Error("there is no room in RAM for a conversation that must wait")
        self.pauses += 1
        self.kept[len(self.kept) - 1].waits = self.pauses

    def next_goes_on(mut self) -> Int:
        """The one that has waited longest need not wait any more. Returns where its question began."""
        var first = -1
        for i in range(len(self.kept)):
            if self.kept[i].waits and (first < 0 or self.kept[i].waits < self.kept[first].waits):
                first = i
        if first < 0:
            return 0
        self.kept[first].waits = 0
        return self.kept[first].began

    def forget_older_states(mut self, vram: Vram):
        """Of the conversation in VRAM, which takes their place."""
        for i in range(len(self.kept) - 1, -1, -1):
            if not self.kept[i].waits and common(self.kept[i].tokens, vram.now.held) == len(self.kept[i].tokens):
                _ = self.kept.pop(i)

    def keep(mut self, mut vram: Vram) raises -> Bool:
        """Saves the conversation in VRAM, in the place of its older states. False if there is no room for it: then nothing is forgotten."""
        if not self.can_keep(vram):
            return False
        self.forget_older_states(vram)
        var places = vram.now.last_points()  # `make_room` may forget points that they count on
        self.make_room(vram, self.needs(vram), goes_on=True)
        var points = vram.points(places)
        var saved = vram.layers.saved(vram.layers.shapes.far, 0, len(vram.now.held))
        self.kept.append(vram.kept(saved^, points^))
        return True

    def change_places(mut self, mut vram: Vram, mut talk: Kept[Saved], at: Int, point: Int) raises -> Bool:
        """For a conversation `talk` from RAM that has no room there beside the one in VRAM: the two change places, one layer after another, so
        that only one layer is there twice. `talk` goes on at `at`, with its return point `point`. False if not even the one in VRAM has room,
        beside the two return points that reading needs: then nothing has changed."""
        ref shapes = vram.layers.shapes
        var soon = 2 * full_point(shapes)
        var beside = soon + (size(talk.points[point].saved) if point >= 0 else 0)
        if not self.can_keep(vram, beside):
            return False
        self.forget_older_states(vram)
        var places = vram.now.last_points()
        self.make_room(vram, self.needs(vram) + beside, goes_on=True)
        var points = vram.points(places)
        var leaves = vram.kept([], points^)
        var n = len(leaves.tokens)
        var bytes = max(shapes.far_bytes(n) + soon, shapes.far_bytes(len(talk.tokens)))
        for p in leaves.points:
            bytes += size(p.saved)
        vram.know(talk, at)
        self.thin_out(vram, bytes, goes_on=True)
        talk.points = vram.now.points.copy()  # the others go before anything new comes
        try:
            for l in shapes.far:
                leaves.saved.extend(vram.layers.saved([l], 0, n))
                var one = talk.saved.pop(0)
                vram.layers.copy(l, 0, at, one, back=True)
                vram.layers.gpu.synchronize()
                _ = one^
        except problem:
            vram.now.clear()  # nothing is known of what is there
            raise problem^
        self.kept.append(leaves^)
        return True
