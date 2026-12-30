"""A packed matrix in the GPU's memory, and which rows of work a block does: what every product is given."""

from shared.forms import ADDED, Scales, TIMES, Weights, _packed


struct Matrix[Form: Weights, N: Int, K: Int](TrivialRegisterPassable):
    """[N, K]: a product takes K numbers and gives N. The sizes are known when the graph is made, so each matrix gets a kernel of its own."""

    comptime WEIGHTS = Self.N * Self.K * Self.Form.BITS // 8  # bytes, before the scales
    comptime BYTES = _packed(Self.N * Self.K, Self.Form.BITS)

    var weights: ImmPointer[UInt8, ImmUntrackedOrigin]
    var beside: ImmPointer[Float32, ImmUntrackedOrigin]
    """A number to add to each output column, if Form.BESIDE is ADDED, or the one that multiplies them all, if it is TIMES. Else not read."""

    @always_inline
    def __init__(out self, weights: ImmPointer[UInt8, ImmUntrackedOrigin]):
        """One with nothing beside it."""
        self.weights = weights
        self.beside = weights.unsafe_bitcast[Float32]()

    @always_inline
    def __init__(out self, pool: ImmPointer[UInt8, ImmUntrackedOrigin], slot: Int, beside: ImmPointer[Float32, ImmUntrackedOrigin], expert: Int):
        """The one in a slot of a pool, which belongs to an expert. `beside` has what all experts have beside theirs."""
        self.weights = pool.unsafe_offset(slot * Self.BYTES)
        self.beside = beside.unsafe_offset(expert * Self.N if Self.Form.BESIDE == ADDED else expert if Self.Form.BESIDE == TIMES else 0)

    @always_inline
    def scales(self) -> Scales:
        return self.weights.unsafe_offset(Self.WEIGHTS).unsafe_bitcast[Float16]()

    @always_inline
    def at(self, column: Int, k: Int) -> ImmPointer[UInt8, ImmUntrackedOrigin]:
        """Where the weights of an output column for the k-th number, and those after it, are. In this order the compiler sees that `k` moves on
        in steps of its own: with one product over both, Q4_0 was 20% slower for a single token."""
        return self.weights.unsafe_offset(column * (Self.K * Self.Form.BITS // 8) + k * Self.Form.BITS // 8)


struct Rows[SHUFFLED: Int = 0](TrivialRegisterPassable):
    """The rows of a result that a block makes. With SHUFFLED, row i belongs to row `order[i] / SHUFFLED` of the input: so many experts are used by
    each token, and the rows are sorted by expert. Otherwise it belongs to row i."""

    var start: Int
    var count: Int
    var order: ImmPointer[UInt32, ImmUntrackedOrigin]

    @always_inline
    def __init__(out self: Rows[0], start: Int, count: Int):
        self.start = start
        self.count = count
        self.order = ImmPointer[UInt32, ImmUntrackedOrigin].unsafe_dangling()

    @always_inline
    def __init__(out self, start: Int, count: Int, order: ImmPointer[UInt32, ImmUntrackedOrigin]):
        self.start = start
        self.count = count
        self.order = order

    @always_inline
    def end(self) -> Int:
        return self.start + self.count

    @always_inline
    def source(self, row: Int) -> Int:
        comptime if Self.SHUFFLED > 0:
            return Int(self.order[unsafe_offset=row]) // Self.SHUFFLED
        return row
