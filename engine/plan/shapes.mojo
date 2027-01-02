"""What every layer remembers of a conversation, and how many bytes a part of it takes. Moving it is for memory/layers.mojo.

There are three kinds of layers. Most remember everything: a row of keys and values for each position. Some see only the last `window`
tokens and keep little more than those, in a circle. Some have a memory of fixed size that every token changes (linear attention, or
a mixing of neighbours). A fixed one behaves like a window of 0 positions: it can only go on from where it is.

Where a model has both of these, the ones with a window follow the fixed ones: a return point is one position, and for a layer with a
window it holds the whole window before that position.
"""

from base.system import NUMBER
from shared.agreed import ALL, FIXED, WINDOW


struct Memory(Copyable, Movable):
    """What one layer remembers of a conversation: keys and values [2, positions, heads, numbers of a head] in bfloat16 or float8_e4m3fn,
    or a fixed number of float32."""

    var kind: String
    var shape: List[Int]
    var bytes: Int  # of one number

    def __init__(out self, kind: String, type: String, var shape: List[Int]) raises:
        if kind not in [ALL, WINDOW, FIXED] or type not in ["bf16", "fp8", "f32"] or (kind == FIXED) != (type == "f32"):
            raise Error("a memory of kind ", kind, " and type ", type, " is not known")
        self.kind = kind
        self.shape = shape^
        self.bytes = NUMBER if type == "f32" else 2 if type == "bf16" else 1

    def fixed(self) -> Bool:
        return self.kind == FIXED

    def positions(self) -> Int:
        return self.shape[1]

    def row(self) -> Int:
        """Bytes of one position's keys, and of its values."""
        return self.shape[2] * self.shape[3] * self.bytes

    def size(self) -> Int:
        return self.shape[0] * self.bytes if self.fixed() else 2 * self.positions() * self.row()


struct Shapes(Copyable, Movable):
    """All layers of a model."""

    var about: List[Memory]
    var far: List[Int]  # the layers that remember everything
    var near: List[Int]  # the others
    var still: List[Int]  # those of them that have a fixed size
    var fixed: Bool  # whether there are such
    var window: Int  # that decides where a conversation can go on: 0 if some have a fixed size
    var before_point: Int  # the window of the others then
    var circle: Int  # positions that the layers with a window have room for; 0 for a fixed size

    def __init__(out self, var about: List[Memory], window: Int):
        self.about = about^
        self.far = List[Int]()
        self.near = List[Int]()
        self.still = List[Int]()
        self.circle = 0
        for l in range(len(self.about)):
            if self.about[l].kind == ALL:
                self.far.append(l)
                continue
            self.near.append(l)
            if self.about[l].fixed():
                self.still.append(l)
            else:
                self.circle = self.about[l].positions()
        self.fixed = len(self.still) > 0
        self.window = 0 if self.fixed else window
        self.before_point = window if self.fixed else 0
        if self.fixed:
            self.circle = 0

    def begin(self, l: Int, first: Int, end: Int) -> Int:
        """Where layer `l` begins in a return point from `first` to `end`."""
        return max(end - self.before_point, 0) if self.fixed and self.about[l].kind == WINDOW else first

    def bytes(self, l: Int, first: Int, end: Int) -> Int:
        """Of layer `l`'s positions from `first` to `end`."""
        return self.about[l].size() if self.about[l].fixed() else 2 * (end - self.begin(l, first, end)) * self.about[l].row()

    def far_bytes(self, tokens: Int) -> Int:
        """Of a conversation, in the layers that remember everything."""
        var out = 0
        for l in self.far:
            out += self.bytes(l, 0, tokens)
        return out

    def point_bytes(self, first: Int, end: Int) -> Int:
        """Of a return point, which is what the other layers know from `first` to `end`."""
        var out = 0
        for l in self.near:
            out += self.bytes(l, first, end)
        return out

    def one_point(self) -> Int:
        """Of a return point that holds no more than it must."""
        return self.point_bytes(0, self.window + self.before_point)
