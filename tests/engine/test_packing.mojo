"""Whether weights stay what they are on their way from a model's file to the kernels: blocks of anything, in every form that files have, are packed
as the engine does it, and read back as the kernels read them. Without the GPU. Usage: test_packing.

A new form in shared/forms/ needs its lines in `meant`, written from GGUF's description of it and not from ours.
"""

from std.memory import bitcast
from std.sys import exit

from base.system import Room, at, peek
from runtime.weights import pack, unpack
from shared.forms import Blocks, BlocksOf, Group, KINDS, MXFP4, Scales, _packed
from shared.forms.form import load

comptime ROWS = 6
comptime K = 512  # numbers in a row
comptime IQ4_NL: List[Float32] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
comptime SMALL: List[Float32] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]

comptime Numbers = SIMD[DType.float32, 32]


struct Chance:
    var state: UInt32

    def __init__(out self):
        self.state = 2463534242

    def below(mut self, n: Int) -> Int:
        self.state ^= self.state << 13
        self.state ^= self.state >> 17
        self.state ^= self.state << 5
        return Int(self.state >> 4) % n


def half(address: Int) -> Float32:
    return bitcast[DType.float16](peek[DType.uint8](address).cast[DType.uint16]() | peek[DType.uint8](address + 1).cast[DType.uint16]() << 8).cast[DType.float32]()


def bits(address: Int, first: Int, n: Int) -> Int:
    return Int(peek[DType.uint8](address)) >> first & ((1 << n) - 1)


def signed(address: Int) -> Float32:
    return Float32(peek[DType.int8](address))


def meant[kind: Int](b: Int, i: Int) raises -> Float32:
    """Number i of the block at b."""
    comptime if kind == 2 or kind == 20:  # Q4_0, IQ4_NL
        var code = bits(b + 2 + i % 16, 4 * (i // 16), 4)
        return half(b) * (Float32(code - 8) if kind == 2 else materialize[IQ4_NL]()[code])
    elif kind == 8:  # Q8_0
        return half(b) * signed(b + 2 + i)
    elif kind == 39:  # MXFP4
        return materialize[SMALL]()[bits(b + 1 + i % 16, 4 * (i // 16), 4)] * Float32(2) ** (bits(b, 0, 8) - 128)
    elif kind == 40:  # NVFP4: its codes stand for twice their numbers
        var power = bits(b + i // 16, 3, 4)
        var part = Float32(bits(b + i // 16, 0, 3)) / 8
        var code = bits(b + 4 + i // 16 * 8 + i % 8, 4 * (i % 16 // 8), 4)
        return materialize[SMALL]()[code] / 2 * ((1 + part) * Float32(2) ** (power - 7) if power else part / 64)
    elif kind == 14:  # Q6_K
        var h = i // 128
        var q = i % 128 // 32
        var code = bits(b + 64 * h + 32 * (q % 2) + i % 32, 4 * (q // 2), 4) + 16 * bits(b + 128 + 32 * h + i % 32, 2 * q, 2)
        return half(b + 208) * signed(b + 192 + i // 16) * Float32(code - 32)
    elif kind == 12 or kind == 13:  # Q4_K, Q5_K: two units, eight pairs of 6-bit numbers, perhaps the fifth bits, the codes
        var g = i // 32
        var scale = bits(b + 4 + g % 4, 0, 6) if g < 4 else bits(b + 12 + g % 4, 0, 4) + 16 * bits(b + 4 + g % 4, 6, 2)
        var less = bits(b + 8 + g % 4, 0, 6) if g < 4 else bits(b + 12 + g % 4, 4, 4) + 16 * bits(b + 8 + g % 4, 6, 2)
        var codes = b + (16 if kind == 12 else 48)
        var code = bits(codes + 32 * (g // 2) + i % 32, 4 * (g % 2), 4)
        comptime if kind == 13:
            code += 16 * bits(b + 16 + i % 32, g, 1)
        return half(b) * Float32(scale * code) - half(b + 2) * Float32(less)
    else:
        raise Error("there is no description of this form here")


def off(x: Numbers, right: Numbers, most: Float32) -> Int:
    return Int(not abs(x - right).reduce_max() <= most)


def fill[B: Blocks](mut chance: Chance, b: Int):
    """A block of anything, but with scales as a model could have them."""
    for i in range(B.BYTES):
        at(b)[unsafe_offset=i] = UInt8(chance.below(256))

    def scale(place: Int) {mut chance, imm}:
        var x = bitcast[DType.uint16](Float16(Float32(chance.below(2000) - 1000) / 50000 + 0.00001))
        at(b)[unsafe_offset=place] = UInt8(x & 255)
        at(b)[unsafe_offset=place + 1] = UInt8(x >> 8)

    comptime if B.GGUF == 39:
        at(b)[unsafe_offset=0] = UInt8(128 - 24 + chance.below(40))  # all that float16 can hold
    elif B.GGUF == 40:
        for i in range(4):
            at(b)[unsafe_offset=i] &= 127
    else:
        scale(208 if B.GGUF == 14 else 0)
        comptime if B.GGUF == 12 or B.GGUF == 13:
            scale(2)


def check[B: Blocks](mut chance: Chance) raises -> Int:
    comptime Form = B.Packed
    comptime ALL = ROWS * K // B.WEIGHTS
    var blocks = Room(ALL * B.BYTES)
    for n in range(ALL):
        fill[B](chance, blocks.address + n * B.BYTES)
    # in two goes, as the two tensors that become one matrix
    comptime BYTES = _packed(ROWS * K, Form.BITS)
    var packed = Room(BYTES + 1)
    at(packed.address)[unsafe_offset=BYTES] = 77
    comptime FIRST = ALL // 3
    var good = pack(B.GGUF, blocks.address + FIRST * B.BYTES, ALL - FIRST, packed.address, FIRST, ALL)
    good &= pack(B.GGUF, blocks.address, FIRST, packed.address, 0, ALL)
    good &= at(packed.address)[unsafe_offset=BYTES] == 77  # not a byte more
    var plain = Room(4 * K)

    var wrong = 0
    var scales = Scales(unsafe_from_address=packed.address + ROWS * K * Form.BITS // 8)
    for row in range(ROWS):
        unpack(B.GGUF, blocks.address + row * (K // B.WEIGHTS) * B.BYTES, K // B.WEIGHTS, plain.address, 3)
        for g in range(K // 32):
            var right = Numbers(0)
            for i in range(32):
                var place = row * K + 32 * g + i
                right[i] = meant[B.GGUF](blocks.address + place // B.WEIGHTS * B.BYTES, place % B.WEIGHTS)
            var largest = abs(right).reduce_max()
            wrong += off(bitcast[DType.float32, 32](load[128](plain.address + 128 * g)), 3 * right, 3e-5 * largest)
            var codes = Group(0)
            for i in range(Form.BITS):
                codes[i] = peek[DType.uint32](packed.address + (row * K + 32 * g) * Form.BITS // 8, i)
            var numbers = bitcast[DType.int8, 32](Form.signed(codes)).cast[DType.float32]()
            comptime if Form.BITS == 4:
                wrong += off(bitcast[DType.int8, 32](bitcast[DType.uint8, 32](Form.stored(codes)) - UInt8(Form.PLUS)).cast[DType.float32](), numbers, 0)
            var two = Form.scale(scales, K // 32, row, g)
            # a form that becomes 8 bits is rounded there, to 127 steps
            comptime NEAR = Float32(1e-5) if Form.BITS == 4 or B.GGUF == 8 else Float32(0.51 / 127)
            comptime if Form.HALVES:
                var by = SIMD[DType.float32, 16](two[0]).join(SIMD[DType.float32, 16](two[1]))
                wrong += off(numbers * by, right, NEAR * largest)
                # with one scale for both halves, each number is rounded to 127 steps of what the larger half can hold
                var even, one = Form.evened(codes, two)
                wrong += off(bitcast[DType.int8, 32](even).cast[DType.float32]() * one, right, 0.51 * 12 / 127 * max(two[0], two[1]))
            else:
                wrong += off(numbers * two[0] - two[1], right, NEAR * largest)
    print("OK  " if good and wrong == 0 else "FAIL", "GGUF's form", B.GGUF, "as", Form.BITS, "bits:", ROWS * K, "numbers,", wrong, "wrong groups" if good else "wrong groups, and not packed")
    _ = (blocks^, packed^, plain^)
    return Int(not good or wrong > 0)


def main() raises:
    var chance = Chance()
    var failed = 0
    comptime for i in range(KINDS):
        failed += check[BlocksOf[i]](chance)

    # What cannot be packed is said, and nothing else
    var block = Room(64)
    var to = Room(64)
    for i in range(17):
        at(block.address)[unsafe_offset=i] = 0
    var fits = pack(MXFP4.GGUF, block.address, 1, to.address, 0, 1)  # 2 ** -128, but only zeros
    at(block.address)[unsafe_offset=5] = 1
    var refused = not pack(MXFP4.GGUF, block.address, 1, to.address, 0, 1)
    at(block.address)[unsafe_offset=0] = 128 + 16
    refused &= not pack(MXFP4.GGUF, block.address, 1, to.address, 0, 1)
    refused &= not pack(0, block.address, 1, to.address, 0, 1)
    try:
        unpack(0, block.address, 1, to.address, 1)
        refused = False
    except problem:
        refused &= "GGUF type 0" in String(problem)
    print("OK  " if fits and refused else "FAIL", "scales that do not fit, and forms that are not known")
    _ = (block^, to^)
    exit(Int(failed > 0 or not fits or not refused))
