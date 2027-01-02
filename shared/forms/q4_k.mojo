"""Q4_K: 4 bits, with scales and something to take away in 6 bits. And Q5_K, which has a fifth bit beside and becomes 8 bits."""

from std.memory import bitcast

from .form import Blocks, Floats, Group, Scales, Weights, _halves, half, load, pack_rounded, put
from .q8_0 import Whole8


struct Blocks4(Weights):
    """GGUF's Q4_K: numbers from 0 to 15 in Signed4's order. Every 256 weights have 16 bytes for the scales and what is taken away."""

    comptime NAME = "q4_k"
    comptime BITS = 4
    comptime LESS = True
    comptime BLOCK = 256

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


struct Q4_K(Blocks):
    """16 bytes about scales, then 256 weights: 32 in the low halves of 32 bytes, 32 in the high ones, and so on."""

    comptime GGUF = 12
    comptime WEIGHTS = 256
    comptime BYTES = 144
    comptime Packed = Blocks4

    @staticmethod
    def numbers(block: Int, to: Floats, by: Float32):
        _numbers[0](block, to, by)

    @staticmethod
    @always_inline
    def pack(block: Int, weights: Int, scales: Int) -> Bool:
        for part in range(4):
            var x = load(block + 16 + 32 * part)
            var y = load(block + 32 + 32 * part)
            put(weights + 32 * part, (x & 15) | y << 4)
            put(weights + 32 * part + 16, x >> 4 | (y & 240))
        put(scales, load(block))
        return True


struct Q5_K(Blocks):
    """The same, with the weights' fifth bits in 32 bytes before the others."""

    comptime GGUF = 13
    comptime WEIGHTS = 256
    comptime BYTES = 176
    comptime Packed = Whole8

    @staticmethod
    def numbers(block: Int, to: Floats, by: Float32):
        _numbers[32](block, to, by)

    @staticmethod
    def pack(block: Int, weights: Int, scales: Int) -> Bool:
        return pack_rounded[Self](block, weights, scales)


def _numbers[FIFTH: Int](block: Int, to: Floats, by: Float32):
    """FIFTH: the bytes with the fifth bits."""
    for part in range(8):
        var both = load[1](block + 12 + part % 4)[0]
        var scale_bits = load[1](block + 4 + part % 4)[0]
        var less_bits = load[1](block + 8 + part % 4)[0]
        var s = scale_bits & 63
        var l = less_bits & 63
        if part >= 4:
            s = (scale_bits >> 2 & 48) | (both & 15)
            l = (less_bits >> 2 & 48) | both >> 4
        var scale = s.cast[DType.float32]() * half(block)
        var less = l.cast[DType.float32]() * half(block + 2)
        var x = load[32](block + 16 + FIFTH + 32 * (part // 2))
        x = x >> 4 if part % 2 else x & 15
        comptime if FIFTH > 0:
            x |= (load[32](block + 16) >> UInt8(part) & 1) << 4
        to.unsafe_store(32 * part, (x.cast[DType.float32]() * scale - less) * by)
