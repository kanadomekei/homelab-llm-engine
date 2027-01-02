"""The conversation in VRAM: what is known of it (plan/places.mojo) and its layers (layers.mojo), which only change together."""

from memory.layers import Layers, There
from plan.places import Kept, Now, Point

comptime Saved = List[There]  # some layers' bytes in RAM


struct Vram(Movable):
    var layers: Layers
    var now: Now[Saved]
    var marked: Int  # its length at `mark`
    var numbers: Int  # return points so far

    def __init__(out self, var layers: Layers):
        self.now = Now[Saved](partly=len(layers.shapes.near) > 0, fixed=layers.shapes.fixed, window=layers.shapes.window, circle=layers.shapes.circle)
        self.marked = 0
        self.numbers = 0
        self.layers = layers^

    def leave(mut self) raises:
        """Nothing is known any more of what is there: the next step begins at position 0."""
        self.layers.gpu.synchronize()
        self.now.clear()

    # To RAM

    def new_point(mut self, first: Int, end: Int, var saved: Saved) -> Point[Saved]:
        self.numbers += 1
        return Point[Saved](first, end, saved^, self.numbers)

    def new_point(mut self, first: Int, end: Int) raises -> Point[Saved]:
        return self.new_point(first, end, self.layers.saved(self.layers.shapes.near, first, end))

    def points(mut self, places: List[Tuple[Int, Int]]) raises -> List[Point[Saved]]:
        """Its return points, with those at `places`: what it needs to go on later from where it is (Now.last_points)."""
        var out = self.now.points.copy()
        for place in places:
            out.append(self.new_point(place[0], place[1]))
        return out^

    def kept(self, var saved: Saved, var points: List[Point[Saved]]) -> Kept[Saved]:
        """What is known of it, with these layers' bytes."""
        var out = Kept[Saved](self.now.held.copy(), self.now.asked, saved^, points^)
        out.began = self.now.began
        out.shared = self.now.shared
        return out^

    # From RAM

    def bring(mut self, talk: Kept[Saved], at: Int) raises:
        """Makes the first `at` tokens of `talk` the conversation here. `synchronize` before `talk` goes."""
        for i in range(len(self.layers.shapes.far)):
            self.layers.copy(self.layers.shapes.far[i], 0, at, talk.saved[i], back=True)
        self.know(talk, at)

    def know(mut self, talk: Kept[Saved], at: Int):
        """The first `at` tokens of `talk` are here now. What it needs for its next question can be told at once, before `return_to`."""
        self.now.held = List[Int](talk.tokens[:at])
        self.now.asked = talk.asked
        self.now.began = talk.began
        self.now.oldest = at
        self.now.points = talk.points.copy()
        self.now.wishes.clear()

    def return_to(mut self, at: Int, first: Int, saved: Saved) raises:
        """Puts the layers that do not remember everything back to position `at`. `saved` begins at `first`. `synchronize` before it goes."""
        var begin = max(at - self.layers.shapes.window, 0)
        for i in range(len(self.layers.shapes.near)):
            self.layers.copy(self.layers.shapes.near[i], begin, at, saved[i], begin - first, back=True)
        self.now.oldest = begin if not self.layers.shapes.fixed else at

    # Trying tokens that may turn out wrong

    def mark(mut self) raises:
        self.layers.mark()
        self.marked = len(self.now.held)

    def take_back(mut self, right: Int) raises -> Int:
        """Of the tokens since `mark` only the first `right` were right. Returns how many of those must be read again."""
        if self.layers.shapes.fixed:
            self.layers.back_to_mark()
            self.now.oldest = self.marked
            self.now.held.shrink(self.marked)
            return right
        self.now.held.shrink(self.marked + right)
        return 0
