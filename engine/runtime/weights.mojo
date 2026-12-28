"""4- to 8-bit weights, from the forms they have in GGUF files to the ones that our GPU operations read, or to plain numbers.
format/weights.json lists them."""

from std.math import ldexp, round
from std.memory import bitcast

from base.system import *

comptime Q4_0 = 2  # GGUF's numbers of the forms
comptime Q8_0 = 8
comptime Q4_K = 12
comptime Q5_K = 13
comptime Q6_K = 14
comptime IQ4_NL = 20
comptime MXFP4 = 39
comptime NVFP4 = 40
comptime Line = SIMD[DType.uint8, 16]
comptime NL = SIMD[DType.float32, 16](-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def block(kind: Int) raises -> Tuple[Int, Int]:
    """How many weights a block has, and how many bytes."""
    if kind == Q4_0 or kind == IQ4_NL:
        return (32, 18)
    if kind == Q8_0:
        return (32, 34)
    if kind == Q4_K:
        return (256, 144)
    if kind == Q5_K:
        return (256, 176)
    if kind == Q6_K:
        return (256, 210)
    if kind == MXFP4:
        return (32, 17)
    if kind == NVFP4:
        return (64, 36)
    raise Error("weights of GGUF type ", kind, " are not known here")


def expert_form(kind: Int) raises -> String:
    """The form in which the kernels get experts of this one: what `pack` makes of it. As in format/weights.json."""
    if kind == Q4_0:
        return "q4_0"
    if kind == Q4_K:
        return "q4_k"
    if kind == MXFP4:
        return "mxfp4"
    if kind == NVFP4:
        return "nvfp4"
    if kind == Q8_0 or kind == Q5_K or kind == Q6_K or kind == IQ4_NL:
        return "q8_0"
    raise Error("weights of GGUF type ", kind, " are not known here")


@always_inline
def line(address: Int) -> Line:
    return at(address).unsafe_load[width=16, alignment=1](0)


@always_inline
def put(address: Int, x: SIMD[DType.uint8, _]):
    at(address).unsafe_store[alignment=1](0, x)


def pack(kind: Int, source: Int, blocks: Int, to: Int, first: Int, all: Int) -> Bool:
    """Puts blocks first, first + 1, ... of a matrix with `all` of them where they belong: all weights come first, then all scales.

    False if a number does not fit.
    """
    if kind == Q4_0:  # a scale, and 32 weights whose low halves are the first 16
        for i in range(blocks):
            var b = source + 18 * i
            put(to + 16 * (first + i), line(b + 2))
            put(to + 16 * all + 2 * (first + i), at(b).unsafe_load[width=2, alignment=1](0))
        return True
    if kind == Q4_K:  # 16 bytes about scales, then 256 weights: 32 in the low halves of 32 bytes, 32 in the high ones, and so on
        for i in range(blocks):
            var b = source + 144 * i
            var out = to + 128 * (first + i)
            for part in range(4):
                var x = line(b + 16 + 32 * part)
                var y = line(b + 32 + 32 * part)
                put(out + 32 * part, (x & 15) | y << 4)
                put(out + 32 * part + 16, x >> 4 | (y & 240))
            put(to + 128 * all + 16 * (first + i), line(b))
        return True
    if kind == NVFP4:  # a scale byte for each 16 weights, then their codes, the first 8 in the low halves; here two neighbours share a byte
        for i in range(blocks):
            var b = source + 36 * i
            var out = to + 32 * (first + i)
            for half in range(2):
                var x = line(b + 4 + 16 * half)
                var low = (x & 15).deinterleave()
                var high = (x >> 4).deinterleave()
                var pairs = (low[0] | low[1] << 4, high[0] | high[1] << 4)  # four bytes for each eight weights
                for eight in range(2):
                    put(out + 16 * half + 8 * eight, pairs[0].slice[4]() if eight == 0 else pairs[0].slice[4, offset=4]())
                    put(out + 16 * half + 8 * eight + 4, pairs[1].slice[4]() if eight == 0 else pairs[1].slice[4, offset=4]())
            put(to + 32 * all + 4 * (first + i), at(b).unsafe_load[width=4, alignment=1](0))
        return True
    if kind == Q8_0:
        for i in range(blocks):
            var b = source + 34 * i
            put(to + 32 * (first + i), at(b + 2).unsafe_load[width=32, alignment=1](0))
            put(to + 32 * all + 2 * (first + i), at(b).unsafe_load[width=2, alignment=1](0))
        return True
    if kind == Q5_K or kind == Q6_K or kind == IQ4_NL:  # to 8 bits, as Q8_0
        var groups = 1 if kind == IQ4_NL else 8  # of 32 weights in a block
        var bytes = 176 if kind == Q5_K else 210 if kind == Q6_K else 18
        var numbers = List[Float32](length=32 * groups, fill=0)
        for i in range(blocks):
            unpack(kind, source + bytes * i, 1, Int(numbers.unsafe_ptr()), 1)
            for part in range(groups):
                var x = numbers.unsafe_ptr().unsafe_offset(32 * part).unsafe_load[width=32]()
                var scale = (abs(x).reduce_max() / 127).cast[DType.float16]()
                var by = 1 / scale.cast[DType.float32]() if scale > 0 else Float32(0)
                var whole = round(x * by).clamp(-127, 127).cast[DType.int8]()
                var bits = bitcast[DType.uint16](scale)
                put(to + 32 * (groups * (first + i) + part), bitcast[DType.uint8, 32](whole))
                put(to + 32 * groups * all + 2 * (groups * (first + i) + part), SIMD[DType.uint8, 2](UInt8(bits & 255), UInt8(bits >> 8)))
        return True
    if kind != MXFP4:
        return False
    for i in range(blocks):  # a byte e for the scale 2 ** (e - 128), then weights as in Q4_0; here two neighbours share a byte
        var b = source + 17 * i
        var x = line(b + 1)
        var low = (x & 15).deinterleave()
        var high = (x >> 4).deinterleave()
        var out = to + 16 * (first + i)
        put(out, low[0] | low[1] << 4)
        put(out + 8, high[0] | high[1] << 4)
        var e = Int(at(b)[]) - 128
        var scale = 0  # as float16
        if -14 <= e <= 15:
            scale = (e + 15) << 10
        elif -24 <= e < -14:
            scale = 1 << (e + 24)
        elif x.reduce_or() & 0x77 != 0:
            return False
        elif e > 15:
            scale = 31 << 10
        put(to + 16 * all + 2 * (first + i), SIMD[DType.uint8, 2](UInt8(scale & 255), UInt8(scale >> 8)))
    return True


def half(address: Int) -> Float32:
    """A float16 anywhere in memory."""
    return bitcast[DType.float16](at(address)[].cast[DType.uint16]() | at(address + 1)[].cast[DType.uint16]() << 8).cast[DType.float32]()


def unpack(kind: Int, source: Int, blocks: Int, to: Int, by: Float32):
    """One row of a matrix as float32, multiplied by `by`."""
    var out = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=to)
    if kind == Q4_0:
        for i in range(blocks):
            var b = source + 18 * i
            var scale = half(b)
            var x = line(b + 2)
            out.unsafe_store(32 * i, ((x & 15).cast[DType.float32]() - 8) * scale * by)
            out.unsafe_store(32 * i + 16, ((x >> 4).cast[DType.float32]() - 8) * scale * by)
    elif kind == IQ4_NL:
        for i in range(blocks):
            var b = source + 18 * i
            var scale = half(b) * by
            var x = line(b + 2)
            for j in range(16):
                out[unsafe_offset=32 * i + j] = NL[Int(x[j] & 15)] * scale
                out[unsafe_offset=32 * i + 16 + j] = NL[Int(x[j] >> 4)] * scale
    elif kind == Q8_0:
        for i in range(blocks):
            var b = source + 34 * i
            var x = bitcast[DType.int8, 32](at(b + 2).unsafe_load[width=32, alignment=1](0))
            out.unsafe_store(32 * i, x.cast[DType.float32]() * half(b) * by)
    elif kind == Q6_K:  # 256 weights' low 4 bits, their high 2 bits, a whole number as scale for every 16, and one float16 for all
        for i in range(blocks):
            var b = source + 210 * i
            var unit = half(b + 208) * by
            for part in range(8):
                var low = at(b + 64 * (part // 4) + 32 * (part % 2)).unsafe_load[width=32, alignment=1](0)
                var high = at(b + 128 + 32 * (part // 4)).unsafe_load[width=32, alignment=1](0) >> UInt8(2 * (part % 4)) & 3
                low = low >> 4 if part % 4 > 1 else low & 15
                var x = (low | high << 4).cast[DType.float32]() - 32
                var scales = bitcast[DType.int8, 2](at(b + 192 + 2 * part).unsafe_load[width=2, alignment=1](0)).cast[DType.float32]() * unit
                out.unsafe_store(256 * i + 32 * part, x.slice[16]() * scales[0])
                out.unsafe_store(256 * i + 32 * part + 16, x.slice[16, offset=16]() * scales[1])
    else:  # Q4_K: two units, eight 6-bit scales and eight 6-bit numbers to take away, then weights from 0 to 15. Q5_K has their fifth bits before them
        var fifth = 32 if kind == Q5_K else 0
        for i in range(blocks):
            var b = source + (144 + fifth) * i
            for part in range(8):
                var both = at(b + 12 + part % 4)[]
                var scale_bits = at(b + 4 + part % 4)[]
                var less_bits = at(b + 8 + part % 4)[]
                var s = scale_bits & 63
                var l = less_bits & 63
                if part >= 4:
                    s = (scale_bits >> 2 & 48) | (both & 15)
                    l = (less_bits >> 2 & 48) | both >> 4
                var scale = s.cast[DType.float32]() * half(b)
                var less = l.cast[DType.float32]() * half(b + 2)
                var x = at(b + 16 + fifth + 32 * (part // 2)).unsafe_load[width=32, alignment=1](0)
                x = x >> 4 if part % 2 else x & 15
                if fifth:
                    x |= (at(b + 16).unsafe_load[width=32, alignment=1](0) >> UInt8(part) & 1) << 4
                out.unsafe_store(256 * i + 32 * part, (x.cast[DType.float32]() * scale - less) * by)
