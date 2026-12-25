"""Whether each form of weights gives the right products on the GPU: random numbers, against a plain calculation on the CPU.

A new form in kernels/products/weights.mojo needs its line in `plain`, written from the form's description and not from the kernel.
"""

from kernels.products.many_tokens import TILE, TILE_ROWS, TILE_THREADS, _product_tile
from kernels.products.numbers import SILU, _rounded, _swiglu
from kernels.products.one_token import MOE_THREADS, MOE_TILE, _gemv_floats, _gemv_whole, _round
from kernels.products.weights import FormOf, MXFP4, Q4_0, Q4_K, Weights, Whole8
from max.gpu import block_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from std.memory import bitcast, unsafe_stack_allocation
from std.sys import exit
from std.time import perf_counter_ns

comptime Q8_0 = 3  # not one of the experts' forms, so it has no number in weights.mojo
comptime Of[what: Int]: Weights = Whole8 if what == Q8_0 else FormOf[what]
comptime F = DType.float32
comptime K = 4  # rows of work for each token, where they are shuffled as for experts


def many[Form: Weights, SHUFFLED: Int, GATED: Bool, ACT: Int](
    y: MutPointer[Float32, MutUntrackedOrigin],
    whole: ImmPointer[UInt8, ImmUntrackedOrigin],
    w: ImmPointer[UInt8, ImmUntrackedOrigin],
    bias: ImmPointer[Float32, ImmUntrackedOrigin],
    order: ImmPointer[UInt32, ImmUntrackedOrigin],
    rows: Int32,
    n: Int32,
    k: Int32,
):
    var tiles = Int(n) // TILE
    var start = Int(block_idx.x) // tiles * TILE_ROWS
    var scales = w.unsafe_offset(Int(n) * Int(k) * Form.BITS // 8).unsafe_bitcast[Float16]()
    _product_tile[Form, SHUFFLED, GATED, ACT](y, whole, _rounded(Int(k)), w, scales, start, min(Int(rows) - start, TILE_ROWS), Int(block_idx.x) % tiles, Int(n), Int(k), bias, order)


def one[Form: Weights](
    y: MutPointer[Float32, MutUntrackedOrigin],
    x: ImmPointer[Float32, ImmUntrackedOrigin],
    whole: ImmPointer[UInt8, ImmUntrackedOrigin],
    w: ImmPointer[UInt8, ImmUntrackedOrigin],
    bias: ImmPointer[Float32, ImmUntrackedOrigin],
    order: ImmPointer[UInt32, ImmUntrackedOrigin],
    rows: Int32,
    n: Int32,
    k: Int32,
):
    comptime if Form.FLOATS:
        var ready = unsafe_stack_allocation[1, Float32, address_space=.shared]()
        var scales = w.unsafe_offset(Int(n) * Int(k) * Form.BITS // 8).unsafe_bitcast[Float16]()
        _gemv_floats[Form, False, SHUFFLED=K](y, x, w, scales, 0, Int(rows), Int(block_idx.x), Int(n), Int(k), ready.unsafe_origin_cast[MutUntrackedOrigin](), order)
    else:
        _gemv_whole[Form, K](y, whole, _rounded(Int(k)), w, 0, Int(rows), Int(block_idx.x), Int(n), Int(k), bias, order)


struct Chance:
    var state: UInt32

    def __init__(out self):
        self.state = 2463534242

    def next(mut self) -> UInt32:
        self.state ^= self.state << 13
        self.state ^= self.state >> 17
        self.state ^= self.state << 5
        return self.state

    def number(mut self) -> Float32:
        """From -1 to 1."""
        return Float32(self.next() >> 8) / 8388608 - 1


def plain[what: Int](w: List[UInt8], n: Int, k: Int, column: Int, i: Int) -> Float32:
    """One weight, straight from the description of its form."""
    var ends = n * k * (8 if what == Q8_0 else 4) // 8
    var g = i // 32

    def half(at: Int) {imm} -> Float32:
        return bitcast[DType.float16](UInt16(w[at]) | UInt16(w[at + 1]) << 8).cast[DType.float32]()

    comptime if what == Q8_0:
        return Float32(bitcast[DType.int8](w[column * k + i])) * half(ends + 2 * (column * k // 32 + g))
    var line = column * k // 2 + g * 16
    comptime if what == MXFP4:
        var code = Int(w[line + i % 32 // 2] >> UInt8(4 * (i % 2))) & 15
        var sizes: List[Float32] = [0, 1, 2, 3, 4, 6, 8, 12]
        return (sizes[code & 7] if code < 8 else -sizes[code & 7]) * half(ends + 2 * (column * k // 32 + g))
    var code = Int(w[line + i % 16] >> UInt8(4 * (i % 32 // 16))) & 15
    comptime if what == Q4_0:
        return Float32(code - 8) * half(ends + 2 * (column * k // 32 + g))
    # Q4_K: 4 bytes with two units, then the pairs of 6-bit numbers
    var at = ends + 16 * (column * k // 256 + i // 256)
    var s = g % 4
    var scale = Int(w[at + 4 + s])
    var less = Int(w[at + 8 + s])
    if g % 8 < 4:
        scale &= 63
        less &= 63
    else:
        scale = (scale >> 6 << 4) | (Int(w[at + 12 + s]) & 15)
        less = (less >> 6 << 4) | (Int(w[at + 12 + s]) >> 4)
    return Float32(code * scale) * half(at) - Float32(less) * half(at + 2)


def weights[what: Int](mut chance: Chance, n: Int, k: Int) -> List[UInt8]:
    comptime Form: Weights = Of[what]
    var w = List[UInt8]()
    for _ in range(n * k * Form.BITS // 8):
        w.append(UInt8(chance.next() & 255))
    for g in range(n * k // 32 if what != Q4_K else n * k // 256 * 8):
        if what == Q4_K and g % 8 >= 2:  # two units, then 12 bytes of anything
            w.append(UInt8(chance.next() & 255))
            w.append(UInt8(chance.next() & 255))
            continue
        var bits = bitcast[DType.uint16]((abs(chance.number()) / 100 + 0.001).cast[DType.float16]())
        w.append(UInt8(bits & 255))
        w.append(UInt8(bits >> 8))
    return w^


def on_gpu[T: DType](ctx: DeviceContext, x: List[Scalar[T]]) raises -> DeviceBuffer[T]:
    var there = ctx.enqueue_create_host_buffer[T](len(x))
    for i in range(len(x)):
        there[i] = x[i]
    var here = ctx.enqueue_create_buffer[T](len(x))
    here.enqueue_copy_from(there)
    ctx.synchronize()
    return here^


def back[T: DType](ctx: DeviceContext, x: DeviceBuffer[T]) raises -> HostBuffer[T]:
    var there = ctx.enqueue_create_host_buffer[T](len(x))
    there.enqueue_copy_from(x)
    ctx.synchronize()
    return there^


def far(ctx: DeviceContext, y: DeviceBuffer[F], right: List[Float32], sizes: List[Float32]) raises -> Float32:
    """The largest difference, as a part of the sum of all sizes that went into a number."""
    var got = back(ctx, y)
    var most = Float32(0)
    for i in range(len(right)):
        var off = abs(got[i] - right[i]) / sizes[i]
        most = max(most, off if off == off else 1e9)
    return most


def check[what: Int](ctx: DeviceContext, name: String) raises -> Bool:
    comptime Form: Weights = Of[what]
    comptime TOKENS = 35
    comptime ROWS = TOKENS * K  # two whole tiles and a part of one
    var n = 256
    var k = 768
    var chance = Chance()
    var w = weights[what](chance, n, k)
    var x = List[Float32]()
    var bias = List[Float32]()
    var order = List[UInt32]()
    for _ in range(TOKENS * k):
        x.append(chance.number())
    for _ in range(n):
        bias.append(chance.number())
    for i in range(ROWS):
        order.append(UInt32(i))
    for i in range(ROWS):
        var other = Int(chance.next() % UInt32(ROWS))
        order[i], order[other] = order[other], order[i]
    var gx = on_gpu(ctx, x)
    var gw = on_gpu(ctx, w)
    var gb = on_gpu(ctx, bias)
    var go = on_gpu(ctx, order)
    var gwhole = ctx.enqueue_create_buffer[DType.uint8](TOKENS * _rounded(k))
    _round[False, SILU](gwhole.unsafe_ptr(), gx.unsafe_ptr().as_imm(), gx.unsafe_ptr().as_imm().unsafe_bitcast[Int32](), TOKENS, k, _rounded(k), 0, ctx)
    var whole = back(ctx, gwhole)

    # What should come out: from the rounded input, and for one token's floats from the input itself
    var matrix = List[Float32]()
    for c in range(n):
        for i in range(k):
            matrix.append(plain[what](w, n, k, c, i))
    var right = [List[Float32](), List[Float32]()]
    var sizes = List[Float32]()
    var worst_round = Float32(0)
    var seen = [List[Float32](), List[Float32]()]
    for t in range(TOKENS):
        for i in range(k):
            var by = bitcast[F](UInt32(whole[t * _rounded(k) + k + i // 32 * 8]) | UInt32(whole[t * _rounded(k) + k + i // 32 * 8 + 1]) << 8 | UInt32(whole[t * _rounded(k) + k + i // 32 * 8 + 2]) << 16 | UInt32(whole[t * _rounded(k) + k + i // 32 * 8 + 3]) << 24)
            seen[0].append(Float32(bitcast[DType.int8](whole[t * _rounded(k) + i])) * by)
            seen[1].append(x[t * k + i])
            worst_round = max(worst_round, abs(seen[0][t * k + i] - x[t * k + i]) / by)
    for row in range(ROWS):
        var t = Int(order[row]) // K
        for c in range(n):
            var sum = [Float64(0), Float64(0)]
            var size = Float64(1)
            for i in range(k):
                var a = Float64(matrix[c * k + i])
                sum[0] += a * Float64(seen[0][t * k + i])
                sum[1] += a * Float64(seen[1][t * k + i])
                size += abs(a * Float64(x[t * k + i]))
            var add = Float64(bias[c]) if Form.BIASED else 0
            right[0].append(Float32(sum[0] + add))
            right[1].append(Float32(sum[1] + add))
            sizes.append(Float32(size))

    # Many tokens
    var y = ctx.enqueue_create_buffer[F](ROWS * n)
    ctx.enqueue_function[many[Form, K, False, SILU]](y.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), gwhole.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gw.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gb.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), go.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
        Int32(ROWS), Int32(n), Int32(k), grid_dim=n // TILE * ((ROWS + TILE_ROWS - 1) // TILE_ROWS), block_dim=TILE_THREADS)
    var off_many = far(ctx, y, right[0], sizes)
    # One token at a time
    y.enqueue_fill(0)
    ctx.enqueue_function[one[Form]](y.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), gx.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gwhole.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gw.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gb.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), go.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
        Int32(ROWS), Int32(n), Int32(k), grid_dim=n // MOE_TILE, block_dim=MOE_THREADS)
    var off_one = far(ctx, y, right[1 if Form.FLOATS else 0], sizes)
    # With the activation: in steps of the 8-bit result
    var off_gated = Float32(0)
    comptime for ACT in range(3):
        var joined = ctx.enqueue_create_buffer[F](ROWS * _rounded(n // 2) // 4)
        ctx.enqueue_function[many[Form, K, True, ACT]](joined.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), gwhole.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gw.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gb.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), go.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            Int32(ROWS), Int32(n), Int32(k), grid_dim=n // TILE * ((ROWS + TILE_ROWS - 1) // TILE_ROWS), block_dim=TILE_THREADS)
        var got = back(ctx, joined)
        var bytes = got.unsafe_ptr().unsafe_bitcast[Int8]()
        for row in range(ROWS):
            for c in range(n // 2):
                var should = _swiglu[ACT](SIMD[F, 8](right[0][row * n + c]), SIMD[F, 8](right[0][row * n + n // 2 + c]))[0]
                var by = got[row * _rounded(n // 2) // 4 + n // 2 // 4 + c // 32 * 2]
                var step = Float32(bytes[unsafe_offset=row * _rounded(n // 2) + c])
                var off = abs(step - should / by) if by != 0 else abs(step) + abs(should)  # 32 zeros have no scale
                off_gated = max(off_gated, off if off == off else 1e9)
    var good = off_many < 1e-5 and off_one < 1e-5 and off_gated < 0.6 and worst_round < 0.51
    print("  OK  " if good else "  BAD ", name, "many tokens off by", off_many, " one token", off_one, " with activation", off_gated, "of a step")
    return good


def time[what: Int](ctx: DeviceContext, name: String) raises:
    """2,048 tokens times a matrix of 2,816 by 2,816: to compare before and after a change."""
    comptime Form: Weights = Of[what]
    comptime N = 2816
    var gw = ctx.enqueue_create_buffer[DType.uint8](N * N * Form.BITS // 8 * 9 // 8)
    gw.enqueue_fill(1)
    var gx = ctx.enqueue_create_buffer[DType.uint8](2048 * _rounded(N))
    gx.enqueue_fill(0)
    var y = ctx.enqueue_create_buffer[F](2048 * N)
    var best = Float64(1e9)
    for turn in range(30):
        ctx.synchronize()
        var t = perf_counter_ns()
        for _ in range(10):
            ctx.enqueue_function[many[Form, 0, False, SILU]](y.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), gx.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gw.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gx.unsafe_ptr().as_imm().unsafe_bitcast[Float32]().unsafe_origin_cast[ImmUntrackedOrigin](), gx.unsafe_ptr().as_imm().unsafe_bitcast[UInt32]().unsafe_origin_cast[ImmUntrackedOrigin](),
                Int32(2048), Int32(N), Int32(N), grid_dim=N // TILE * (2048 // TILE_ROWS), block_dim=TILE_THREADS)
        ctx.synchronize()
        if turn > 4:
            best = min(best, Float64(perf_counter_ns() - t) / 1e7)
    print("       ", name, Float64(Int(best * 1000)) / 1000, "ms for 2048 tokens")


def main() raises:
    var ctx = DeviceContext()
    comptime forms = 4
    var good = True
    var names: List[String] = ["Q4_0 ", "MXFP4", "Q4_K ", "Q8_0 "]
    comptime for what in range(forms):
        good &= check[what](ctx, names[what])
    comptime for what in range(forms):
        time[what](ctx, names[what])
    if not good:
        exit(1)
