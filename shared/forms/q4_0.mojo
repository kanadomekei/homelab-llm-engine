"""Q4_0: whole numbers in 4 bits. And IQ4_NL, which has the same blocks but other values, and becomes 8 bits."""

from .form import Blocks, Floats, Group, Weights, _halves, half, load, pack_rounded, put
from .q8_0 import Whole8


struct Signed4(Weights):
    """GGUF's Q4_0: numbers from -8 to 7, stored plus 8. The low halves of 16 bytes hold the first 16, the high halves the others."""

    comptime NAME = "q4_0"
    comptime BITS = 4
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


struct Q4_0(Blocks):
    """A float16 as scale, then 32 weights. The low halves of the 16 bytes are the first 16."""

    comptime GGUF = 2
    comptime WEIGHTS = 32
    comptime BYTES = 18
    comptime Packed = Signed4

    @staticmethod
    def numbers(block: Int, to: Floats, by: Float32):
        var scale = half(block)
        var x = load(block + 2)
        to.unsafe_store(0, ((x & 15).cast[DType.float32]() - 8) * scale * by)
        to.unsafe_store(16, ((x >> 4).cast[DType.float32]() - 8) * scale * by)

    @staticmethod
    @always_inline
    def pack(block: Int, weights: Int, scales: Int) -> Bool:
        put(weights, load(block + 2))
        put(scales, load[2](block))
        return True


comptime VALUES = SIMD[DType.float32, 16](-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


struct IQ4_NL(Blocks):
    """Q4_0's blocks, but the 16 codes stand for VALUES, which lie closer together near 0."""

    comptime GGUF = 20
    comptime WEIGHTS = 32
    comptime BYTES = 18
    comptime Packed = Whole8

    @staticmethod
    def numbers(block: Int, to: Floats, by: Float32):
        var scale = half(block) * by
        var x = load(block + 2)
        for i in range(16):
            to[unsafe_offset=i] = VALUES[Int(x[i] & 15)] * scale
            to[unsafe_offset=16 + i] = VALUES[Int(x[i] >> 4)] * scale

    @staticmethod
    def pack(block: Int, weights: Int, scales: Int) -> Bool:
        return pack_rounded[Self](block, weights, scales)
