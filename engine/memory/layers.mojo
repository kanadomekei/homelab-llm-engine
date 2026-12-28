"""What every layer remembers of the conversation, in VRAM, and moving parts of it to RAM and back.

There are three kinds of layers. Most remember everything: a row of keys and values for each position. Some see only the last `window`
tokens and keep little more than those, in a circle. Some have a memory of fixed size that every token changes (linear attention, or
a mixing of neighbours). A fixed one behaves like a window of 0 positions: it can only go on from where it is.

Where a model has both of these, the ones with a window follow the fixed ones: a return point is one position, and for a layer with a
window it holds the whole window before that position.
"""

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from base.system import NUMBER, Writer

comptime Here = DeviceBuffer[DType.uint8]
comptime There = HostBuffer[DType.uint8]


comptime ALL = "all"  # the kinds, as models/shared/memories.py writes them
comptime WINDOW = "window"
comptime FIXED = "fixed"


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


struct Layers(Movable):
    var gpu: DeviceContext[]
    var memory: List[Here]
    var about: List[Memory]
    var far: List[Int]  # the layers that remember everything
    var near: List[Int]  # the others
    var fixed: Bool  # whether some of those have a fixed size
    var window: Int  # that decides where a conversation can go on: 0 if some have a fixed size
    var before_point: Int  # the window of the others then
    var circle: Int  # positions that the layers with a window have room for; 0 for a fixed size
    var still: List[Int]  # the fixed ones
    var before: List[Here]  # they as they were at `mark`

    def __init__(out self, gpu: DeviceContext[], var memory: List[Here], var about: List[Memory], window: Int) raises:
        self.gpu = gpu
        self.memory = memory^
        self.about = about^
        self.far = List[Int]()
        self.near = List[Int]()
        for l in range(len(self.about)):
            if self.about[l].kind == ALL:
                self.far.append(l)
            else:
                self.near.append(l)
        self.still = List[Int]()
        self.circle = 0
        for l in self.near:
            if self.about[l].fixed():
                self.still.append(l)
            else:
                self.circle = self.about[l].positions()
        self.fixed = len(self.still) > 0
        self.window = 0 if self.fixed else window
        self.before_point = window if self.fixed else 0
        if self.fixed:
            self.circle = 0
        self.before = List[Here]()

    # How much it is

    def begin(self, l: Int, first: Int, end: Int) -> Int:
        """Where layer `l` begins in a return point from `first` to `end`."""
        return max(end - self.before_point, 0) if self.fixed and self.about[l].kind == WINDOW else first

    def bytes(self, l: Int, first: Int, end: Int) -> Int:
        """Of layer `l`'s positions from `first` to `end`."""
        return self.about[l].size() if self.about[l].fixed() else 2 * (end - self.begin(l, first, end)) * self.about[l].row()

    def one_point(self) -> Int:
        """Bytes of a return point."""
        return self.bytes(self.near, 0, self.window + self.before_point)

    def bytes(self, layers: List[Int], first: Int, end: Int) -> Int:
        var out = 0
        for l in layers:
            out += self.bytes(l, first, end)
        return out

    # Between VRAM and RAM

    def copy(self, l: Int, first: Int, end: Int, host: There, skip: Int = 0, back: Bool = False) raises:
        """Layer l's positions from `first` to `end`, to or from `host`'s positions from `skip` on. `synchronize` before `host` goes."""
        if self.about[l].fixed():
            if back:
                self.memory[l].enqueue_copy_from(host)
            else:
                host.enqueue_copy_from(self.memory[l])
            return
        var row = self.about[l].row()
        var positions = self.about[l].positions()
        var there = len(host) // (2 * row)
        var begin = self.begin(l, first, end)
        var now = begin
        while now < end:
            var at = now % positions
            var n = min(end - now, positions - at)
            for i in range(2):  # keys, values
                var a = self.memory[l].create_sub_buffer[DType.uint8]((i * positions + at) * row, n * row)
                var b = host.create_sub_buffer[DType.uint8]((i * there + skip + now - begin) * row, n * row)
                if back:
                    a.enqueue_copy_from(b)
                else:
                    b.enqueue_copy_from(a)
            now += n

    def saved(self, layers: List[Int], first: Int, end: Int) raises -> List[There]:
        """New buffers in RAM with these layers' positions, which are still on their way."""
        var out = List[There]()
        for l in layers:
            out.append(self.gpu.enqueue_create_host_buffer[DType.uint8](self.bytes(l, first, end)))
            self.copy(l, first, end, out[len(out) - 1])
        return out^

    def write(self, mut w: Writer, l: Int, first: Int, end: Int, host: There) raises:
        """Layer l's positions from `first` to `end` to a file. `host` begins at `first`, and may know more than up to `end`: a point is cut
        short when the conversation goes on in another way."""
        if self.about[l].fixed():
            w.write(Int(host.unsafe_ptr()), len(host))
            return
        var row = self.about[l].row()
        for i in range(2):  # keys, values
            w.write(Int(host.unsafe_ptr()) + i * (len(host) // 2), (end - self.begin(l, first, end)) * row)

    # Trying something, for layers of a fixed size: the others need only be overwritten

    def mark(mut self) raises:
        """Notes the fixed ones as they are, in VRAM."""
        if not self.fixed:
            return
        if len(self.before) == 0:
            for l in self.still:
                self.before.append(self.gpu.enqueue_create_buffer[DType.uint8](self.about[l].size()))
        for i in range(len(self.still)):
            self.before[i].enqueue_copy_from(self.memory[self.still[i]])

    def back_to_mark(self) raises:
        for i in range(len(self.before)):
            self.memory[self.still[i]].enqueue_copy_from(self.before[i])


def size(buffers: List[There]) -> Int:
    var out = 0
    for b in buffers:
        out += len(b)
    return out
