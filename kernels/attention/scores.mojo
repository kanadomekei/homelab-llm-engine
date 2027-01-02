"""What a score depends on besides query and key. Each way is a struct here, and all that attention (../device/nvidia/attention_tile.mojo) asks of it
is in `Scores`. A new one needs a struct, and an operation in step.mojo that hands over what it reads.
"""

from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer


trait Scores(DevicePassable, TrivialRegisterPassable):
    """Tokens are counted from the first of this step, heads from the first of a token."""

    comptime SINKS: Bool = False
    """Each head has one more score to share its weights with, that of a position whose value is 0: `sink`."""
    comptime CHOSEN: Bool = False
    """A token does not see every position before it: `seen` says which."""
    comptime AWAY: Int = 0
    """So many numbers are what a query `asks` of distances, and `with_more` adds what they give to a score. 0: nothing."""

    @always_inline
    def sink(self, token: Int, head: Int, heads: Int) -> Float32:
        return 0

    @always_inline
    def seen(self, token: Int, number: Int) -> Int32:
        """A bit for every SEEN_BLOCK of the SEEN_NUMBER positions from `number` * SEEN_NUMBER on."""
        return -1

    @always_inline
    def asks[N: Int](self, token: Int, head: Int, heads: Int) -> SIMD[DType.float32, N]:
        """N is AWAY."""
        return SIMD[DType.float32, N](0)

    @always_inline
    def with_more[N: Int](self, score: Float32, distance: Int, asked: SIMD[DType.float32, N]) -> Float32:
        """It gets the score, as adding outside changes how the compiler rounds: Inkling then gives other numbers."""
        return score

    def _to_device_type(self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]):
        target.unsafe_bitcast[Self]()[] = self


struct Everything(Scores):
    """Nothing else: a token sees all of its window."""

    comptime device_type = Self

    def __init__(out self):
        pass


struct WithSinks(Scores):
    """Each head has a score for looking at nothing: `sinks` [heads]."""

    comptime device_type = Self
    comptime SINKS = True
    var sinks: ImmPointer[Float32, ImmUntrackedOrigin]

    def __init__(out self, sinks: ImmPointer[Float32, ImmUntrackedOrigin]):
        self.sinks = sinks

    @always_inline
    def sink(self, token: Int, head: Int, heads: Int) -> Float32:
        return self.sinks[unsafe_offset=head]


struct OverChosen(Scores):
    """Each token sees only the blocks of positions whose bits are set: `bits` [tokens, words], from chosen.mojo. That needs window 0."""

    comptime device_type = Self
    comptime CHOSEN = True
    var bits: ImmPointer[UInt16, ImmUntrackedOrigin]
    var words: Int

    def __init__(out self, bits: ImmPointer[UInt16, ImmUntrackedOrigin], words: Int):
        self.bits = bits
        self.words = words

    @always_inline
    def seen(self, token: Int, number: Int) -> Int32:
        return self.bits[unsafe_offset=token * self.words + number].cast[DType.int32]()


struct ByDistance[WIDE: Int](Scores):
    """A score also depends on how far away the position is: `table` [extent, WIDE] times what the query asks, `asked` [tokens, heads, WIDE].
    Where the table ends, nothing is added. `sinks` are [tokens, heads]."""

    comptime device_type = Self
    comptime SINKS = True
    comptime AWAY = Self.WIDE
    var sinks: ImmPointer[Float32, ImmUntrackedOrigin]
    var asked: ImmPointer[Float32, ImmUntrackedOrigin]
    var table: ImmPointer[Float32, ImmUntrackedOrigin]
    var extent: Int

    def __init__(
        out self,
        sinks: ImmPointer[Float32, ImmUntrackedOrigin],
        asked: ImmPointer[Float32, ImmUntrackedOrigin],
        table: ImmPointer[Float32, ImmUntrackedOrigin],
        extent: Int,
    ):
        self.sinks = sinks
        self.asked = asked
        self.table = table
        self.extent = extent

    @always_inline
    def sink(self, token: Int, head: Int, heads: Int) -> Float32:
        return self.sinks[unsafe_offset=token * heads + head]

    @always_inline
    def asks[N: Int](self, token: Int, head: Int, heads: Int) -> SIMD[DType.float32, N]:
        var source = self.asked.unsafe_offset((token * heads + head) * N)
        var out = SIMD[DType.float32, N](0)
        comptime for i in range(N // 4):
            out = out.insert[offset=4 * i](source.unsafe_offset(4 * i).unsafe_load[width=4, alignment=16]())
        return out

    @always_inline
    def with_more[N: Int](self, score: Float32, distance: Int, asked: SIMD[DType.float32, N]) -> Float32:
        if distance >= self.extent:
            return score
        var more = Float32(0)
        comptime for j in range(N // 4):
            var some = self.table.unsafe_offset(distance * N + 4 * j).unsafe_load[width=4, alignment=16]()
            more += (asked.slice[4, offset=4 * j]() * some).reduce_add()
        return score + more
