"""Small floats in 4 bits: MXFP4, and NVFP4 with finer scales."""

from max.gpu.intrinsics import byte_permute
from std.math import ldexp, round
from std.memory import bitcast
from std.sys.info import is_nvidia_gpu

from .form import ADDED, Blocks, Floats, Group, Scales, TIMES, Weights, load, put, put_half


struct Float4(Weights):
    """MXFP4: small floats, a sign and one of 0, 1, 2, 3, 4, 6, 8, 12. In order, two in each byte."""

    comptime NAME = "mxfp4"
    comptime BITS = 4
    comptime BESIDE = ADDED
    comptime PLUS = 16
    comptime BLOCK = 64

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


struct Halves4(Weights):
    """NVFP4: MXFP4's small floats in the same order, but with a scale for every 16. A scale is a byte, 4 bits of exponent and 3 of fraction.

    One instruction takes 32 weights, which must share a scale. So both halves get the same one, fine enough to use all 8 bits: the
    numbers from 0 to 12 become up to 127, and what rounding them changes is as little as with the products' inputs.
    """

    comptime NAME = "nvfp4"
    comptime BITS = 4
    comptime BLOCK = 64
    comptime HALVES = True
    comptime BESIDE = TIMES

    @staticmethod
    @always_inline
    def signed(codes: Group) -> Group:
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
def four_bytes(low: UInt32, high: UInt32, codes: UInt32) -> UInt32:
    """Four bytes of the table of eight (`low`, `high`), by the four codes in the lower 16 bits of `codes`. A code's highest bit makes it a
    0, as no byte of ours is above 127."""
    comptime if is_nvidia_gpu():
        return byte_permute(low, high, codes)
    else:
        var out = UInt32(0)
        comptime for i in range(4):
            var code = codes >> UInt32(4 * i) & 15
            var byte = (low if code & 4 == 0 else high) >> (8 * (code & 3)) & 255
            out |= (byte if code < 8 else 0) << UInt32(8 * i)
        return out


struct MXFP4(Blocks):
    """A byte e for the scale 2 ** (e - 128), then 32 weights as in Q4_0. The kernels want neighbours to share a byte."""

    comptime GGUF = 39
    comptime WEIGHTS = 32
    comptime BYTES = 17
    comptime Packed = Float4

    @staticmethod
    def numbers(block: Int, to: Floats, by: Float32):
        var scale = ldexp(Float32(1), Int32(load[1](block)[0]) - 128) * by
        var x = load(block + 1)
        for i in range(16):
            to[unsafe_offset=i] = SIZES[Int(x[i] & 15)] * scale
            to[unsafe_offset=16 + i] = SIZES[Int(x[i] >> 4)] * scale

    @staticmethod
    @always_inline
    def pack(block: Int, weights: Int, scales: Int) -> Bool:
        var x = load(block + 1)
        var low = (x & 15).deinterleave()
        var high = (x >> 4).deinterleave()
        put(weights, low[0] | low[1] << 4)
        put(weights + 8, high[0] | high[1] << 4)
        var e = Int(load[1](block)[0]) - 128
        var scale = 0  # as float16
        if -14 <= e <= 15:
            scale = (e + 15) << 10
        elif -24 <= e < -14:
            scale = 1 << (e + 24)
        elif x.reduce_or() & 0x77 != 0:
            return False
        elif e > 15:
            scale = 31 << 10
        put_half(scales, UInt16(scale))
        return True


struct NVFP4(Blocks):
    """A scale byte for each 16 of 64 weights, then their codes, for each 16 the first 8 in the low halves. The kernels want neighbours to
    share a byte."""

    comptime GGUF = 40
    comptime WEIGHTS = 64
    comptime BYTES = 36
    comptime Packed = Halves4

    @staticmethod
    def numbers(block: Int, to: Floats, by: Float32):
        for part in range(4):
            var scale = _small_float(UInt32(load[1](block + part)[0])) * by
            var x = load[8](block + 4 + 8 * part)
            for i in range(8):
                to[unsafe_offset=16 * part + i] = SIZES[Int(x[i] & 15)] * scale
                to[unsafe_offset=16 * part + 8 + i] = SIZES[Int(x[i] >> 4)] * scale

    @staticmethod
    @always_inline
    def pack(block: Int, weights: Int, scales: Int) -> Bool:
        for part in range(4):
            var x = load[8](block + 4 + 8 * part)
            var low = (x & 15).deinterleave()
            var high = (x >> 4).deinterleave()
            put(weights + 8 * part, low[0] | low[1] << 4)
            put(weights + 8 * part + 4, high[0] | high[1] << 4)
        put(scales, load[4](block))
        return True


comptime SIZES = SIMD[DType.float32, 16](0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
"""What the 16 codes stand for."""
