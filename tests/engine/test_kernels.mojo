"""Whether each form of weights gives the right products on the GPU: random numbers, against a plain calculation on the CPU.

A new form in kernels/products/weights.mojo needs its line in `plain`, written from the form's description and not from the kernel.
"""

from kernels.device import JOIN_THREADS, MANY_ROWS, MOST_BLOCKS, _join_kernel, _kernel, _threads
from kernels.attention.scores import Everything
from kernels.attention.turn import THREADS as TURN_THREADS, _turn_kernel
from kernels.pointers import as_imm, as_mut
from kernels.device import TILE, TILE_ROWS, TILE_THREADS, _product_tile
from kernels.products.mixer import MIXER_THREADS, _up_mix_kernel
from kernels.products.numbers import _rounded, _swiglu
from kernels.products.one_token import MOE_THREADS, MOE_TILE, _gemv_floats, _gemv_whole, _round
from kernels.products.weights import ADDED, FormOf, TIMES, Weights
from max.gpu import block_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from std.math import exp
from std.memory import bitcast, unsafe_stack_allocation
from std.sys import exit
from std.time import perf_counter_ns

comptime FORMS = 5
comptime FORM[i: Int]: StaticString = "q4_0" if i == 0 else "mxfp4" if i == 1 else "q4_k" if i == 2 else "nvfp4" if i == 3 else "q8_0"
comptime ACT[i: Int]: StaticString = "silu" if i == 0 else "gelu" if i == 1 else "clamped" if i == 2 else "situ"
comptime F = DType.float32
comptime K = 4  # rows of work for each token, where they are shuffled as for experts


def many[Form: Weights, SHUFFLED: Int, GATED: Bool, ACT: StaticString](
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


def plain[what: StaticString](w: List[UInt8], n: Int, k: Int, column: Int, i: Int) -> Float32:
    """One weight, straight from the description of its form."""
    var ends = n * k * (8 if what == "q8_0" else 4) // 8
    var g = i // 32

    def half(at: Int) {imm} -> Float32:
        return bitcast[DType.float16](UInt16(w[at]) | UInt16(w[at + 1]) << 8).cast[DType.float32]()

    comptime if what == "q8_0":
        return Float32(bitcast[DType.int8](w[column * k + i])) * half(ends + 2 * (column * k // 32 + g))
    var line = column * k // 2 + g * 16
    comptime if what == "mxfp4" or what == "nvfp4":
        var code = Int(w[line + i % 32 // 2] >> UInt8(4 * (i % 2))) & 15
        var sizes: List[Float32] = [0, 1, 2, 3, 4, 6, 8, 12]
        var weight = sizes[code & 7] if code < 8 else -sizes[code & 7]
        comptime if what == "nvfp4":  # a byte for every 16: 4 bits of exponent, 3 of fraction. The codes stand for twice their numbers
            var byte = Int(w[ends + column * k // 16 + i // 16])
            return weight * Float32(8 + byte % 8) / 8 * Float32(2) ** (byte // 8 - 8)
        return weight * half(ends + 2 * (column * k // 32 + g))
    var code = Int(w[line + i % 16] >> UInt8(4 * (i % 32 // 16))) & 15
    comptime if what == "q4_0":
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


def weights[what: StaticString](mut chance: Chance, n: Int, k: Int) -> List[UInt8]:
    comptime Form: Weights = FormOf[what]
    var w = List[UInt8]()
    for _ in range(n * k * Form.BITS // 8):
        w.append(UInt8(chance.next() & 255))
    for g in range(n * k // 32 if what != "q4_k" else n * k // 256 * 8):
        if what == "q4_k" and g % 8 >= 2:  # two units, then 12 bytes of anything
            w.append(UInt8(chance.next() & 255))
            w.append(UInt8(chance.next() & 255))
            continue
        if what == "nvfp4":  # two scales, neither of them among the smallest, which have no exponent
            w.append(UInt8(32 + chance.next() % 32))
            w.append(UInt8(32 + chance.next() % 32))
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


def check[what: StaticString](ctx: DeviceContext) raises -> Bool:
    comptime Form: Weights = FormOf[what]
    comptime TOKENS = 35
    comptime ROWS = TOKENS * K  # two whole tiles and a part of one
    comptime n = 256
    comptime k = 768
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
    _round[False, "silu", k](gwhole.unsafe_ptr(), gx.unsafe_ptr().as_imm(), gx.unsafe_ptr().as_imm().unsafe_bitcast[Int32](), TOKENS, False, ctx)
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
            var add = Float64(bias[c]) if Form.BESIDE == ADDED else 0
            var by = Float64(bias[0]) if Form.BESIDE == TIMES else 1
            right[0].append(Float32(sum[0] * by + add))
            right[1].append(Float32(sum[1] * by + add))
            sizes.append(Float32(size * abs(by)))

    # Many tokens
    var y = ctx.enqueue_create_buffer[F](ROWS * n)
    ctx.enqueue_function[many[Form, K, False, "silu"]](y.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), gwhole.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gw.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gb.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), go.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
        Int32(ROWS), Int32(n), Int32(k), grid_dim=n // TILE * ((ROWS + TILE_ROWS - 1) // TILE_ROWS), block_dim=TILE_THREADS)
    var off_many = far(ctx, y, right[0], sizes)
    var products = back(ctx, y)
    # One token at a time
    y.enqueue_fill(0)
    ctx.enqueue_function[one[Form]](y.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), gx.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gwhole.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gw.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gb.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), go.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
        Int32(ROWS), Int32(n), Int32(k), grid_dim=n // MOE_TILE, block_dim=MOE_THREADS)
    var off_one = far(ctx, y, right[1 if Form.FLOATS else 0], sizes)
    # With the activation: in steps of the 8-bit result, and from the products just checked, which are not rounded another time
    var off_gated = Float32(0)
    comptime for act in range(4):
        var joined = ctx.enqueue_create_buffer[F](ROWS * _rounded(n // 2) // 4)
        ctx.enqueue_function[many[Form, K, True, ACT[act]]](joined.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), gwhole.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gw.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gb.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), go.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            Int32(ROWS), Int32(n), Int32(k), grid_dim=n // TILE * ((ROWS + TILE_ROWS - 1) // TILE_ROWS), block_dim=TILE_THREADS)
        var got = back(ctx, joined)
        var bytes = got.unsafe_ptr().unsafe_bitcast[Int8]()
        for row in range(ROWS):
            for c in range(n // 2):
                var should = _swiglu[ACT[act]](SIMD[F, 8](products[row * n + c]), SIMD[F, 8](products[row * n + n // 2 + c]))[0]
                var by = got[row * _rounded(n // 2) // 4 + n // 2 // 4 + c // 32 * 2]
                var step = Float32(bytes[unsafe_offset=row * _rounded(n // 2) + c])
                var off = abs(step - should / by) if by != 0 else abs(step) + abs(should)  # 32 zeros have no scale
                off_gated = max(off_gated, off if off == off else 1e9)
    # With two scales in a group the kernel rounds the weights once more, to 8 bits (`evened`): that is as coarse as rounding the input
    var most = Float32(2e-3) if Form.HALVES else 1e-5
    var good = off_many < most and off_one < most and off_gated < 0.6 and worst_round < 0.51
    print("  OK  " if good else "  BAD ", what, "many tokens off by", off_many, " one token", off_one, " with activation", off_gated, "of a step")
    return good


def time[what: StaticString](ctx: DeviceContext) raises:
    """2,048 tokens times a matrix of 2,816 by 2,816: to compare before and after a change."""
    comptime Form: Weights = FormOf[what]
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
            ctx.enqueue_function[many[Form, 0, False, "silu"]](y.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), gx.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gw.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), gx.unsafe_ptr().as_imm().unsafe_bitcast[Float32]().unsafe_origin_cast[ImmUntrackedOrigin](), gx.unsafe_ptr().as_imm().unsafe_bitcast[UInt32]().unsafe_origin_cast[ImmUntrackedOrigin](),
                Int32(2048), Int32(N), Int32(N), grid_dim=N // TILE * (2048 // TILE_ROWS), block_dim=TILE_THREADS)
        ctx.synchronize()
        if turn > 4:
            best = min(best, Float64(perf_counter_ns() - t) / 1e7)
    print("       ", what, Float64(Int(best * 1000)) / 1000, "ms for 2048 tokens")


def check_mixer(ctx: DeviceContext) raises -> Bool:
    """Checks `mixer.up_mix` against a CPU Float64 reference for both single-token and multi-token inputs."""
    comptime ROWS = 4
    comptime DIM = 64
    comptime RANK = 256
    comptime GROUPS = RANK // 32
    var chance = Chance()
    var weight = List[Int8]()
    var scale = List[Float16]()
    for _ in range(ROWS * DIM * RANK):
        weight.append(Int8(Int(chance.next() % 255) - 127))
    for _ in range(ROWS * DIM * GROUPS):
        scale.append((abs(chance.number()) / 50 + 0.001).cast[DType.float16]())
    var packed = List[UInt8]()
    for w in weight:
        packed.append(bitcast[DType.uint8](w))
    for x in scale:
        var bits = bitcast[DType.uint16](x)
        packed.append(UInt8(bits & 255))
        packed.append(UInt8(bits >> 8))
    var gw = on_gpu(ctx, packed)
    var worst = Float32(0)
    var counts: List[Int] = [1, 5]
    for c in range(len(counts)):
        var tokens = counts[c]
        var normed = List[Float32]()
        var down = List[Float32]()
        for _ in range(tokens * ROWS * DIM):
            normed.append(chance.number())
        for _ in range(tokens * RANK):
            down.append(chance.number())
        var gn = on_gpu(ctx, normed)
        var gd = on_gpu(ctx, down)
        var gy = ctx.enqueue_create_buffer[F](tokens * DIM)
        var warps = MIXER_THREADS // 32
        ctx.enqueue_function[_up_mix_kernel[ROWS]](
            as_mut(gy.unsafe_ptr()),
            as_imm(gn.unsafe_ptr()),
            as_imm(gd.unsafe_ptr()),
            as_imm(gw.unsafe_ptr()),
            Int32(tokens),
            Int32(DIM),
            Int32(RANK),
            grid_dim=(tokens * DIM + warps - 1) // warps,
            block_dim=MIXER_THREADS,
        )
        var got = back(ctx, gy)
        var inv_rows = Float64(1) / Float64(ROWS)
        for t in range(tokens):
            for d in range(DIM):
                var acc = Float64(0)
                var mag = Float64(1)
                for r in range(ROWS):
                    var row_idx = r * DIM + d
                    var u = Float64(0)
                    for k in range(RANK):
                        var raw = Float64(down[t * RANK + k]) * inv_rows
                        var gx = raw / (Float64(1) + exp(-raw))
                        u += gx * Float64(weight[row_idx * RANK + k]) * Float64(scale[row_idx * GROUPS + k // 32].cast[DType.float32]())
                    var gate = Float64(1) / (Float64(1) + exp(-u))
                    var nv = Float64(normed[t * ROWS * DIM + row_idx])
                    acc += nv * gate
                    mag += abs(nv)
                var expected = Float32(acc * inv_rows)
                var off = abs(got[t * DIM + d] - expected) / Float32(mag)
                worst = max(worst, off if off == off else 1e9)
    var good = worst < 1e-4
    print("  OK  " if good else "  BAD ", "mixer.up_mix off by", worst)
    return good


def run_attention_path[KV: DType](
    ctx: DeviceContext,
    qkv_prefill: List[BFloat16],
    qkv_decode: List[BFloat16],
    extra: List[Float32],
    speed: List[Float32],
    prefill: Int,
    heads: Int,
    kv_heads: Int,
    held: Int,
) raises -> Tuple[List[Float32], List[Float32]]:
    """Runs `attention.turn` and `attention.step` (prefill + single-token decode) for a given KV dtype."""
    comptime HEAD = 64
    comptime SHARE = 2
    var cols = (heads + 2 * kv_heads) * HEAD
    var g_qkv_p = on_gpu(ctx, qkv_prefill)
    var g_qkv_d = on_gpu(ctx, qkv_decode)
    var g_extra = on_gpu(ctx, extra)
    var g_speed = on_gpu(ctx, speed)
    var g_kv = ctx.enqueue_create_buffer[KV](2 * held * kv_heads * HEAD)
    g_kv.enqueue_fill(0)
    var g_q_p = ctx.enqueue_create_buffer[DType.bfloat16](prefill * heads * HEAD)
    var g_y_p = ctx.enqueue_create_buffer[DType.bfloat16](prefill * heads * HEAD)
    var g_pieces = ctx.enqueue_create_buffer[F](MOST_BLOCKS // kv_heads * heads * (HEAD + 2))
    var start0: List[Int64] = [Int64(0)]
    var g_start0 = on_gpu(ctx, start0)
    ctx.enqueue_function[_turn_kernel[HEAD, False, True, True, KV]](
        as_mut(g_q_p.unsafe_ptr()),
        as_mut(g_kv.unsafe_ptr()),
        as_imm(g_qkv_p.unsafe_ptr()),
        as_imm(g_extra.unsafe_ptr()),
        as_imm(g_speed.unsafe_ptr()),
        as_imm(g_start0.unsafe_ptr()),
        Int32(prefill),
        Int32(cols),
        Int32(heads),
        Int32(kv_heads),
        Int32(held),
        Int32(0),
        grid_dim=(prefill * (cols // HEAD) + TURN_THREADS // 32 - 1) // (TURN_THREADS // 32),
        block_dim=TURN_THREADS,
    )
    ctx.enqueue_function[_kernel[Everything, HEAD, SHARE, True, True, KV]](
        as_mut(g_y_p.unsafe_ptr()),
        as_mut(g_pieces.unsafe_ptr()),
        as_imm(g_q_p.unsafe_ptr()),
        as_imm(g_kv.unsafe_ptr()),
        Int32(prefill),
        Int32(heads),
        Int32(kv_heads),
        Int32(held),
        as_imm(g_start0.unsafe_ptr()),
        Int32(0),
        Everything(),
        grid_dim=(prefill * SHARE + MANY_ROWS - 1) // MANY_ROWS * kv_heads,
        block_dim=_threads(True),
    )
    var g_q_d = ctx.enqueue_create_buffer[DType.bfloat16](heads * HEAD)
    var g_y_d = ctx.enqueue_create_buffer[DType.bfloat16](heads * HEAD)
    var start1: List[Int64] = [Int64(prefill)]
    var g_start1 = on_gpu(ctx, start1)
    ctx.enqueue_function[_turn_kernel[HEAD, False, True, True, KV]](
        as_mut(g_q_d.unsafe_ptr()),
        as_mut(g_kv.unsafe_ptr()),
        as_imm(g_qkv_d.unsafe_ptr()),
        as_imm(g_extra.unsafe_ptr()),
        as_imm(g_speed.unsafe_ptr()),
        as_imm(g_start1.unsafe_ptr()),
        Int32(1),
        Int32(cols),
        Int32(heads),
        Int32(kv_heads),
        Int32(held),
        Int32(0),
        grid_dim=(cols // HEAD + TURN_THREADS // 32 - 1) // (TURN_THREADS // 32),
        block_dim=TURN_THREADS,
    )
    ctx.enqueue_function[_kernel[Everything, HEAD, SHARE, True, False, KV]](
        as_mut(g_y_d.unsafe_ptr()),
        as_mut(g_pieces.unsafe_ptr()),
        as_imm(g_q_d.unsafe_ptr()),
        as_imm(g_kv.unsafe_ptr()),
        Int32(1),
        Int32(heads),
        Int32(kv_heads),
        Int32(held),
        as_imm(g_start1.unsafe_ptr()),
        Int32(0),
        Everything(),
        grid_dim=MOST_BLOCKS // kv_heads * kv_heads,
        block_dim=_threads(False),
    )
    ctx.enqueue_function[_join_kernel[Everything, HEAD]](
        as_mut(g_y_d.unsafe_ptr()),
        as_imm(g_pieces.unsafe_ptr()),
        Int32(heads),
        Int32(kv_heads),
        Int32(held),
        as_imm(g_start1.unsafe_ptr()),
        Int32(0),
        Everything(),
        grid_dim=(heads * HEAD // 2 + JOIN_THREADS - 1) // JOIN_THREADS,
        block_dim=JOIN_THREADS,
    )
    var out_p = back(ctx, g_y_p)
    var out_d = back(ctx, g_y_d)
    var res_p = List[Float32]()
    var res_d = List[Float32]()
    for i in range(len(out_p)):
        res_p.append(out_p[i].cast[DType.float32]())
    for i in range(len(out_d)):
        res_d.append(out_d[i].cast[DType.float32]())
    return (res_p^, res_d^)


def check_fp8_kv(ctx: DeviceContext) raises -> Bool:
    """Checks FP8 (`float8_e4m3fn`) KV cache prefill and decode outputs against BF16 KV reference."""
    comptime HEAD = 64
    var prefill = 12
    var heads = 4
    var kv_heads = 2
    var held = 32
    var cols = (heads + 2 * kv_heads) * HEAD
    var chance = Chance()
    var qkv_p = List[BFloat16]()
    var qkv_d = List[BFloat16]()
    var extra = List[Float32]()
    var speed = List[Float32]()
    for _ in range(prefill * cols):
        qkv_p.append(chance.number().cast[DType.bfloat16]())
    for _ in range(cols):
        qkv_d.append(chance.number().cast[DType.bfloat16]())
    for _ in range(2 * HEAD):
        extra.append(Float32(0.5) + abs(chance.number()) * Float32(0.5))
    extra.append(Float32(1e-6))
    for i in range(HEAD // 2):
        speed.append(Float32(1.0) / Float32(i + 1))
    speed.append(Float32(1.0))
    var ref_pair = run_attention_path[DType.bfloat16](ctx, qkv_p, qkv_d, extra, speed, prefill, heads, kv_heads, held)
    var fp8_pair = run_attention_path[DType.float8_e4m3fn](ctx, qkv_p, qkv_d, extra, speed, prefill, heads, kv_heads, held)
    var off_p = Float32(0)
    var off_d = Float32(0)
    for i in range(len(ref_pair[0])):
        var d = abs(fp8_pair[0][i] - ref_pair[0][i])
        off_p = max(off_p, d if d == d else 1e9)
    for i in range(len(ref_pair[1])):
        var d = abs(fp8_pair[1][i] - ref_pair[1][i])
        off_d = max(off_d, d if d == d else 1e9)
    var good = off_p < 0.08 and off_d < 0.08
    print("  OK  " if good else "  BAD ", "fp8 kv prefill off by", off_p, " decode", off_d)
    return good


def main() raises:
    var ctx = DeviceContext()
    var good = True
    comptime for what in range(FORMS):
        good &= check[FORM[what]](ctx)
    good &= check_mixer(ctx)
    good &= check_fp8_kv(ctx)
    comptime for what in range(FORMS):
        time[FORM[what]](ctx)
    if not good:
        exit(1)
