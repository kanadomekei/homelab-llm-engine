"""What a form of weights has to say of itself, and small steps that several forms share."""

from std.math import round
from std.memory import bitcast, unsafe_stack_allocation

comptime Scales = ImmPointer[Float16, ImmUntrackedOrigin]
comptime Group = SIMD[DType.uint32, 8]  # 32 bytes


# What a form has beside each matrix of an expert
comptime NOTHING = 0
comptime ADDED = 1  # a number for each output column, to add to it
comptime TIMES = 2  # one number, which multiplies all of them


trait Weights:
    """A form as the kernels read it."""

    comptime NAME: StaticString
    """As in format/weights.json, in the graphs and in model.json."""
    comptime BITS: Int
    comptime BLOCK: Int
    """A row of weights must be a multiple of this."""
    comptime BESIDE: Int = NOTHING
    """NOTHING, ADDED or TIMES."""
    comptime LESS: Bool = False
    """A weight is scale * number - less, so a product needs the inputs' sums too."""
    comptime PLUS: Int = 0
    """What each number from `stored` has too much."""
    comptime FLOATS: Bool = False
    """One token's product is made in floats, by `_gemv_floats`, and its input need not be rounded first."""
    comptime HALVES: Bool = False
    """The two halves of a group have scales of their own: `scale` gives both, and `evened` brings them to one."""

    @staticmethod
    def signed(codes: Group) -> Group:
        """A group's numbers, in order, as signed bytes. In 4 bits only the first half of `codes` counts."""
        ...

    @staticmethod
    @always_inline
    def stored(codes: Group) -> Group:
        """The same, PLUS too large where that is quicker."""
        return Self.signed(codes)

    @staticmethod
    @always_inline
    def scale(scales: Scales, groups: Int, column: Int, group: Int) -> SIMD[DType.float32, 2]:
        """What a group's numbers are multiplied by, and what is then taken away. The matrix has `groups` of them in a column."""
        return SIMD[DType.float32, 2](scales[unsafe_offset=column * groups + group].cast[DType.float32](), 0)

    @staticmethod
    @always_inline
    def evened(codes: Group, scales: SIMD[DType.float32, 2]) -> Tuple[Group, Float32]:
        """With HALVES: a group's numbers as signed bytes, and the one scale they then have."""
        return Self.signed(codes), scales[0]


trait Blocks:
    """A form as GGUF files have it: blocks of BYTES with WEIGHTS numbers and what belongs to them. A place in RAM is an address."""

    comptime GGUF: Int
    """GGUF's number of it, as in format/weights.json."""
    comptime WEIGHTS: Int
    comptime BYTES: Int
    comptime Packed: Weights
    """How the kernels get it."""

    @staticmethod
    def numbers(block: Int, to: Floats, by: Float32):
        """The weights as they are meant, multiplied by `by`."""
        ...

    @staticmethod
    def pack(block: Int, weights: Int, scales: Int) -> Bool:
        """Puts a block where the kernels want its weights and its scales. False if a scale does not fit."""
        ...


@always_inline
def _packed(weights: Int, bits: Int = 4) -> Int:
    """Bytes of 4-bit or 8-bit weights with their scales."""
    return weights // 16 * (2 * bits + 1)


@always_inline
def _halves(codes: Group) -> Group:
    var out = Group(0)
    comptime for i in range(4):
        out[i] = codes[i] & 0x0F0F0F0F
        out[4 + i] = (codes[i] >> 4) & 0x0F0F0F0F
    return out


comptime Floats = MutPointer[Float32, MutUntrackedOrigin]
comptime Line = SIMD[DType.uint8, 16]


@always_inline
def load[n: Int = 16](address: Int) -> SIMD[DType.uint8, n]:
    return Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address).unsafe_load[width=n, alignment=1](0)


@always_inline
def put(address: Int, x: SIMD[DType.uint8, _]):
    Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address).unsafe_store[alignment=1](0, x)


@always_inline
def half(address: Int) -> Float32:
    """A float16 anywhere in memory."""
    var two = load[2](address).cast[DType.uint16]()
    return bitcast[DType.float16](two[0] | two[1] << 8).cast[DType.float32]()


def pack_rounded[B: Blocks](block: Int, weights: Int, scales: Int) -> Bool:
    """`pack` for a form that the kernels do not read: its numbers in 8 bits, as Q8_0."""
    var numbers = unsafe_stack_allocation[B.WEIGHTS, Float32]().unsafe_origin_cast[MutUntrackedOrigin]()
    B.numbers(block, numbers, 1)
    comptime for part in range(B.WEIGHTS // 32):
        var x = numbers.unsafe_offset(32 * part).unsafe_load[width=32]()
        var scale = (abs(x).reduce_max() / 127).cast[DType.float16]()
        var by = 1 / scale.cast[DType.float32]() if scale > 0 else Float32(0)
        put(weights + 32 * part, bitcast[DType.uint8, 32](round(x * by).clamp(-127, 127).cast[DType.int8]()))
        put_half(scales + 2 * part, bitcast[DType.uint16](scale))
    return True


@always_inline
def put_half(address: Int, bits: UInt16):
    put(address, SIMD[DType.uint8, 2](UInt8(bits & 255), UInt8(bits >> 8)))
