"""The forms of weights. All that the products know about a form is in its struct here, so a new one needs a struct and a place in `FormOf`.

Every 32 weights are a group with a scale of its own. In 4 bits 16 weights take 9 bytes, laid out by models/shared/gguf.py: a matrix is
[n, k / 2] bytes of weights, then the scales. `scales` points there.

GGUF's Q2_K, Q3_K and Q6_K have a scale for every 16 weights. For them the products must change too: one instruction takes 32 at once.
And the experts' pools are made for 9 bytes for 16 weights (`_packed`).
"""

from std.memory import bitcast
from std.sys import inlined_assembly

# The numbers by which models/shared/layers.py names the 4-bit forms.
comptime Q4_0 = 0
comptime MXFP4 = 1
comptime Q4_K = 2
comptime FormOf[number: Int]: Weights = Signed4 if number == Q4_0 else Float4 if number == MXFP4 else Blocks4

comptime Scales = ImmPointer[Float16, ImmUntrackedOrigin]
comptime Group = SIMD[DType.uint32, 8]  # 32 bytes


trait Weights:
    comptime BITS: Int
    comptime LESS: Bool
    """A weight is scale * number - less, so a product needs the inputs' sums too."""
    comptime BIASED: Bool
    """Each output column has a number to add to it."""
    comptime PLUS: Int
    """What each number from `stored` has too much."""
    comptime BLOCK: Int
    """A row of weights must be a multiple of this."""
    comptime FLOATS: Bool
    """One token's product is made in floats, by `_gemv_floats`, and its input need not be rounded first."""

    @staticmethod
    def signed(codes: Group) -> Group:
        """A group's numbers, in order, as signed bytes. In 4 bits only the first half of `codes` counts."""
        ...

    @staticmethod
    def stored(codes: Group) -> Group:
        """The same, PLUS too large where that is quicker."""
        ...

    @staticmethod
    def scale(scales: Scales, groups: Int, column: Int, group: Int) -> SIMD[DType.float32, 2]:
        """What a group's numbers are multiplied by, and what is then taken away. The matrix has `groups` of them in a column."""
        ...


struct Whole8(Weights):
    """GGUF's Q8_0: signed bytes. The scales are a matrix of their own."""

    comptime BITS = 8
    comptime LESS = False
    comptime BIASED = False
    comptime PLUS = 0
    comptime BLOCK = 64
    comptime FLOATS = True

    @staticmethod
    @always_inline
    def signed(codes: Group) -> Group:
        return codes

    @staticmethod
    @always_inline
    def stored(codes: Group) -> Group:
        return codes

    @staticmethod
    @always_inline
    def scale(scales: Scales, groups: Int, column: Int, group: Int) -> SIMD[DType.float32, 2]:
        return _one_scale(scales, groups, column, group)


struct Signed4(Weights):
    """GGUF's Q4_0: numbers from -8 to 7, stored plus 8. The low halves of 16 bytes hold the first 16, the high halves the others."""

    comptime BITS = 4
    comptime LESS = False
    comptime BIASED = False
    comptime PLUS = 8
    comptime BLOCK = 64
    comptime FLOATS = True

    @staticmethod
    @always_inline
    def signed(codes: Group) -> Group:
        var out = Group(0)
        comptime for i in range(4):
            out[i] = ((codes[i] & 0x0F0F0F0F) | 0x80808080) - 0x08080808 ^ 0x80808080
            out[4 + i] = (((codes[i] >> 4) & 0x0F0F0F0F) | 0x80808080) - 0x08080808 ^ 0x80808080
        return out

    @staticmethod
    @always_inline
    def stored(codes: Group) -> Group:
        return _halves(codes)

    @staticmethod
    @always_inline
    def scale(scales: Scales, groups: Int, column: Int, group: Int) -> SIMD[DType.float32, 2]:
        return _one_scale(scales, groups, column, group)


struct Float4(Weights):
    """MXFP4: small floats, a sign and one of 0, 1, 2, 3, 4, 6, 8, 12. In order, two in each byte."""

    comptime BITS = 4
    comptime LESS = False
    comptime BIASED = True
    comptime PLUS = 16
    comptime BLOCK = 64
    comptime FLOATS = False

    @staticmethod
    @always_inline
    def signed(codes: Group) -> Group:
        var out = Group(0)
        comptime for i in range(4):
            comptime for half in range(2):
                var two = _look_up(codes[i] >> UInt32(16 * half))
                # Byte by byte plus - minus. The highest bit of each byte is kept out of the way of borrows.
                out[2 * i + half] = ((two[0] | 0x80808080) - two[1]) ^ 0x80808080
        return out

    @staticmethod
    @always_inline
    def stored(codes: Group) -> Group:
        var out = Group(0)
        comptime for i in range(4):
            comptime for half in range(2):
                var two = _look_up(codes[i] >> UInt32(16 * half))
                out[2 * i + half] = two[0] + 0x10101010 - two[1]
        return out

    @staticmethod
    @always_inline
    def scale(scales: Scales, groups: Int, column: Int, group: Int) -> SIMD[DType.float32, 2]:
        return _one_scale(scales, groups, column, group)


struct Blocks4(Weights):
    """GGUF's Q4_K: numbers from 0 to 15 in Signed4's order. Every 256 weights have 16 bytes for the scales and what is taken away."""

    comptime BITS = 4
    comptime LESS = True
    comptime BIASED = False
    comptime PLUS = 0
    comptime BLOCK = 256
    comptime FLOATS = False

    @staticmethod
    @always_inline
    def signed(codes: Group) -> Group:
        return _halves(codes)

    @staticmethod
    @always_inline
    def stored(codes: Group) -> Group:
        return _halves(codes)

    @staticmethod
    @always_inline
    def scale(scales: Scales, groups: Int, column: Int, group: Int) -> SIMD[DType.float32, 2]:
        """The 16 bytes: two float16 for all 256, then eight pairs of 6-bit numbers as in GGUF. The first four pairs take the lower
        6 bits of the first eight bytes; the others have their lower 4 bits in the last four bytes and the rest above the first pairs.
        """
        var four = scales.unsafe_bitcast[UInt32]().unsafe_offset((column * (groups // 8) + group // 8) * 4).unsafe_load[width=4, alignment=16]()
        var at = UInt32(8 * (group % 4))
        var scale = four[1] >> at
        var less = four[2] >> at
        if group % 8 >= 4:
            var both = four[3] >> at
            scale = (scale >> 2 & 48) | (both & 15)
            less = (less >> 2 & 48) | (both >> 4 & 15)
        var units = bitcast[DType.float16, 2](four[0]).cast[DType.float32]()
        return units * SIMD[DType.float32, 2](Float32(scale & 63), Float32(less & 63))


@always_inline
def _halves(codes: Group) -> Group:
    var out = Group(0)
    comptime for i in range(4):
        out[i] = codes[i] & 0x0F0F0F0F
        out[4 + i] = (codes[i] >> 4) & 0x0F0F0F0F
    return out


@always_inline
def _one_scale(scales: Scales, groups: Int, column: Int, group: Int) -> SIMD[DType.float32, 2]:
    return SIMD[DType.float32, 2](scales[unsafe_offset=column * groups + group].cast[DType.float32](), 0)


@always_inline
def _look_up(codes: UInt32) -> SIMD[DType.uint32, 2]:
    """The four MXFP4 weights in the lower 16 bits as bytes: those above 0, and those below without their sign. The rest is 0.

    `prmt` looks four codes up in a table of 8 bytes at once. A code's highest bit, here the sign, makes it give the table
    byte's own sign instead, which is 0 for all of these.
    """
    comptime LOOK_UP = "prmt.b32 $0, $1, $2, $3;"
    var low = UInt32(0x03020100)
    var high = UInt32(0x0C080604)
    var plus = inlined_assembly[LOOK_UP, UInt32, constraints="=r,r,r,r", has_side_effect=False](low, high, codes)
    var minus = inlined_assembly[LOOK_UP, UInt32, constraints="=r,r,r,r", has_side_effect=False](low, high, codes ^ 0x8888)
    return SIMD[DType.uint32, 2](plus, minus)


@always_inline
def _packed(weights: Int) -> Int:
    """Bytes of 4-bit weights with their scales."""
    return weights // 16 * 9
