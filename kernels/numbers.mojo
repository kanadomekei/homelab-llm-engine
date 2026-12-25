"""Small steps around the products: the forms of 4-bit weights, the experts' activations, and rounding a product's input to 8 bits."""

from std.math import exp, round
from std.memory import bitcast

# The forms of 4-bit weights. All take 9 bytes for 16 weights, and are laid out by models/shared/gguf.py.
comptime Q4_0 = 0  # weights stored plus 8, with one scale for every 32
comptime MXFP4 = 1  # small floats, with one scale for every 32
comptime Q4_K = 2  # weights from 0 to 15; every 32 have a scale and a number to take away, and both are packed for 256 weights

# An expert multiplies its two halves after one of these.
comptime SILU = 0
comptime GELU = 1  # the tanh form
comptime CLAMPED = 2  # gpt-oss: a sharper silu, both halves held within 7, and 1 added to the second


@always_inline
def _swiglu[ACT: Int](x: SIMD[DType.float32, 8], up: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    comptime if ACT == CLAMPED:
        var a = min(x, 7)
        return a / (1 + exp(-1.702 * a)) * (min(max(up, -7), 7) + 1)
    comptime if ACT == GELU:  # tanh(a) = 1 - 2 / (exp(2a) + 1)
        return x * (1 - 1 / (exp(1.5957691216057308 * (x + 0.044715 * x * x * x)) + 1)) * up
    return x / (1 + exp(-x)) * up


@always_inline
def _scale_and_less(four: SIMD[DType.uint32, 4], group: Int) -> SIMD[DType.float32, 2]:
    """Group `group` % 8 of a Q4_K block of 256 weights: what its weights are multiplied by, and what is then taken away.

    `four`: two float16 for the whole block, then eight pairs of 6-bit numbers as in GGUF. The first four pairs take the lower
    6 bits of the first eight bytes; the others have their lower 4 bits in the last four bytes and the rest above the first pairs.
    """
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
def _rounded(k: Int) -> Int:
    """Bytes of `k` values rounded to 8 bits: every 32 have a float32 scale and an Int32, 8 times their sum."""
    return k + k // 32 * 8


@always_inline
def _write_rounded(row: MutPointer[UInt8, MutUntrackedOrigin], k: Int, part: Int, x: SIMD[DType.float32, 32]):
    """Rounds 32 numbers, group `part` of a row of `k`, to 8-bit whole numbers and writes them with their scale and sum."""
    var most = Float32(0)
    comptime for l in range(32):
        most = max(most, abs(x[l]))
    var scale = most / 127
    var by = 1 / scale if most > 0 else Float32(0)
    var whole = SIMD[DType.uint32, 8](0)
    var sum = Int32(0)
    comptime for l in range(32):
        var v = Int32(round(x[l] * by))
        sum += v
        whole[l // 4] |= (bitcast[DType.uint32](v) & 255) << UInt32(8 * (l % 4))
    comptime for j in range(2):
        row.unsafe_offset(part * 32 + 16 * j).unsafe_bitcast[UInt32]().unsafe_store[width=4, alignment=16](0, whole.slice[4, offset=4 * j]())
    row.unsafe_offset(k + part * 8).unsafe_bitcast[UInt32]().unsafe_store[width=2, alignment=8](0, SIMD[DType.uint32, 2](bitcast[DType.uint32](scale), bitcast[DType.uint32](8 * sum)))
