"""The forms of weights. All that the products know about a form is in its struct here, so a new one needs a struct and a place in `FormOf`.

Every 32 weights are a group with a scale of its own. In 4 bits 16 weights take 9 bytes, laid out by models/gguf/forms.py: a matrix is
[n, k / 2] bytes of weights, then the scales. `scales` points there.

GGUF's Q2_K, Q3_K and Q6_K have a scale for every 16 weights. For them the products must change too: one instruction takes 32 at once.
And the experts' pools are made for 9 bytes for 16 weights (`_packed`).
"""

from std.math import round
from std.memory import bitcast

from .bytes import four_bytes

# The numbers by which models/parts/layers.py names the 4-bit forms.
comptime Q4_0 = 0
comptime MXFP4 = 1
comptime Q4_K = 2
comptime NVFP4 = 3
comptime Q8_0 = 4  # not of 4 bits, but some models have such experts too
comptime FormOf[number: Int]: Weights = Signed4 if number == Q4_0 else Float4 if number == MXFP4 else Blocks4 if number == Q4_K else Halves4 if number == NVFP4 else Whole8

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
    comptime HALVES: Bool
    """The two halves of a group have scales of their own: `scale` gives both, and `evened` brings them to one."""
    comptime TIMES: Bool
    """All of a matrix's products are multiplied by one more number, which stands where BIASED forms have their biases."""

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

    @staticmethod
    def evened(codes: Group, scales: SIMD[DType.float32, 2]) -> Tuple[Group, Float32]:
        """With HALVES: a group's numbers as signed bytes, and the one scale they then have."""
        ...


struct Whole8(Weights):
    """GGUF's Q8_0: signed bytes. The scales are a matrix of their own."""

    comptime BITS = 8
    comptime LESS = False
    comptime BIASED = False
    comptime PLUS = 0
    comptime BLOCK = 64
    comptime FLOATS = True
    comptime HALVES = False
    comptime TIMES = False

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

    @staticmethod
    @always_inline
    def evened(codes: Group, scales: SIMD[DType.float32, 2]) -> Tuple[Group, Float32]:
        return Self.signed(codes), scales[0]


struct Signed4(Weights):
    """GGUF's Q4_0: numbers from -8 to 7, stored plus 8. The low halves of 16 bytes hold the first 16, the high halves the others."""

    comptime BITS = 4
    comptime LESS = False
    comptime BIASED = False
    comptime PLUS = 8
    comptime BLOCK = 64
    comptime FLOATS = True
    comptime HALVES = False
    comptime TIMES = False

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

    @staticmethod
    @always_inline
    def evened(codes: Group, scales: SIMD[DType.float32, 2]) -> Tuple[Group, Float32]:
        return Self.signed(codes), scales[0]


struct Float4(Weights):
    """MXFP4: small floats, a sign and one of 0, 1, 2, 3, 4, 6, 8, 12. In order, two in each byte."""

    comptime BITS = 4
    comptime LESS = False
    comptime BIASED = True
    comptime PLUS = 16
    comptime BLOCK = 64
    comptime FLOATS = False
    comptime HALVES = False
    comptime TIMES = False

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

    @staticmethod
    @always_inline
    def evened(codes: Group, scales: SIMD[DType.float32, 2]) -> Tuple[Group, Float32]:
        return Self.signed(codes), scales[0]


struct Blocks4(Weights):
    """GGUF's Q4_K: numbers from 0 to 15 in Signed4's order. Every 256 weights have 16 bytes for the scales and what is taken away."""

    comptime BITS = 4
    comptime LESS = True
    comptime BIASED = False
    comptime PLUS = 0
    comptime BLOCK = 256
    comptime FLOATS = False
    comptime HALVES = False
    comptime TIMES = False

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

    @staticmethod
    @always_inline
    def evened(codes: Group, scales: SIMD[DType.float32, 2]) -> Tuple[Group, Float32]:
        return Self.signed(codes), scales[0]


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


struct Halves4(Weights):
    """NVFP4: MXFP4's small floats in the same order, but with a scale for every 16. A scale is a byte, 4 bits of exponent and 3 of fraction.

    One instruction takes 32 weights, which must share a scale. So both halves get the same one, fine enough to use all 8 bits: the
    numbers from 0 to 12 become up to 127, and what rounding them changes is as little as with the products' inputs.
    """

    comptime BITS = 4
    comptime LESS = False
    comptime BIASED = False
    comptime PLUS = 0
    comptime BLOCK = 64
    comptime FLOATS = False
    comptime HALVES = True
    comptime TIMES = True

    @staticmethod
    @always_inline
    def signed(codes: Group) -> Group:
        return Float4.signed(codes)

    @staticmethod
    @always_inline
    def stored(codes: Group) -> Group:
        return Float4.signed(codes)

    @staticmethod
    @always_inline
    def scale(scales: Scales, groups: Int, column: Int, group: Int) -> SIMD[DType.float32, 2]:
        var two = scales.unsafe_bitcast[UInt16]()[unsafe_offset=column * groups + group].cast[DType.uint32]()
        return SIMD[DType.float32, 2](_small_float(two & 255), _small_float(two >> 8))

    @staticmethod
    @always_inline
    def evened(codes: Group, scales: SIMD[DType.float32, 2]) -> Tuple[Group, Float32]:
        var one = max(scales[0], scales[1]) * (Float32(12) / 127)
        var out = Group(0)
        comptime for half in range(2):
            var by = scales[half] / one if one > 0 else Float32(0)
            var whole = round(SIMD[DType.float32, 8](0, 1, 2, 3, 4, 6, 8, 12) * by).cast[DType.uint32]()
            var low = whole[0] | whole[1] << 8 | whole[2] << 16 | whole[3] << 24
            var high = whole[4] | whole[5] << 8 | whole[6] << 16 | whole[7] << 24
            comptime for i in range(2):
                comptime for part in range(2):
                    var two = _look_up(codes[2 * half + i] >> UInt32(16 * part), low, high)
                    out[4 * half + 2 * i + part] = ((two[0] | 0x80808080) - two[1]) ^ 0x80808080
        return out, one


@always_inline
def _small_float(byte: UInt32) -> Float32:
    """A scale of NVFP4, halved: the codes stand for numbers twice as large as theirs."""
    if byte < 8:
        return Float32(byte) / 1024
    return bitcast[DType.float32]((byte << 20) + (UInt32(119) << 23))


@always_inline
def _look_up(codes: UInt32, low: UInt32 = 0x03020100, high: UInt32 = 0x0C080604) -> SIMD[DType.uint32, 2]:
    """The four MXFP4 weights in the lower 16 bits as bytes: those above 0, and those below without their sign. The rest is 0.

    `four_bytes` looks four codes up in a table of 8 bytes at once. A code's highest bit, here the sign, makes it give the table
    byte's own sign instead, which is 0 for all of these. `low` and `high` are the table: what 0, 1, 2, 3, 4, 6, 8 and 12 become.
    """
    var plus = four_bytes(low, high, codes)
    var minus = four_bytes(low, high, codes ^ 0x8888)
    return SIMD[DType.uint32, 2](plus, minus)


@always_inline
def _packed(weights: Int, bits: Int = 4) -> Int:
    """Bytes of 4-bit or 8-bit weights with their scales."""
    return weights // 16 * (2 * bits + 1)


@always_inline
def _unpacked(bytes: Int, bits: Int) -> Int:
    """How many weights take so many bytes."""
    return bytes // (2 * bits + 1) * 16
