"""Q8_0: 8-bit whole numbers. And Q6_K, which becomes that."""

from std.memory import bitcast

from .form import Blocks, Floats, Group, Weights, half, load, pack_rounded, put


struct Whole8(Weights):
    """GGUF's Q8_0: signed bytes."""

    comptime NAME = "q8_0"
    comptime BITS = 8
    comptime BLOCK = 64
    comptime FLOATS = True

    @staticmethod
    @always_inline
    def signed(codes: Group) -> Group:
        return codes


struct Q8_0(Blocks):
    """A float16 as scale, then 32 signed bytes."""

    comptime GGUF = 8
    comptime WEIGHTS = 32
    comptime BYTES = 34
    comptime Packed = Whole8

    @staticmethod
    def numbers(block: Int, to: Floats, by: Float32):
        to.unsafe_store(0, bitcast[DType.int8, 32](load[32](block + 2)).cast[DType.float32]() * half(block) * by)

    @staticmethod
    @always_inline
    def pack(block: Int, weights: Int, scales: Int) -> Bool:
        put(weights, load[32](block + 2))
        put(scales, load[2](block))
        return True


struct Q6_K(Blocks):
    """256 weights' low 4 bits, their high 2 bits, a whole number as scale for every 16, and one float16 for all."""

    comptime GGUF = 14
    comptime WEIGHTS = 256
    comptime BYTES = 210
    comptime Packed = Whole8

    @staticmethod
    def numbers(block: Int, to: Floats, by: Float32):
        var unit = half(block + 208) * by
        for part in range(8):
            var low = load[32](block + 64 * (part // 4) + 32 * (part % 2))
            var high = load[32](block + 128 + 32 * (part // 4)) >> UInt8(2 * (part % 4)) & 3
            low = low >> 4 if part % 4 > 1 else low & 15
            var x = (low | high << 4).cast[DType.float32]() - 32
            var scales = bitcast[DType.int8, 2](load[2](block + 192 + 2 * part)).cast[DType.float32]() * unit
            to.unsafe_store(32 * part, x.slice[16]() * scales[0])
            to.unsafe_store(32 * part + 16, x.slice[16, offset=16]() * scales[1])

    @staticmethod
    def pack(block: Int, weights: Int, scales: Int) -> Bool:
        return pack_rounded[Self](block, weights, scales)
