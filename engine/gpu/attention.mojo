"""Attention for a few new tokens over a KV cache, in one GPU kernel.

It reads the cache in place and only the positions in use. The standard ops first copy the whole cache, then score every
position and hide the unused ones.
"""

import extensibility
import max.gpu.primitives.warp as warp
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.sync import barrier
from std.math import exp, sqrt
from std.memory import unsafe_stack_allocation
from std.utils import StaticTuple

comptime THREADS = 256
comptime WARPS = THREADS // 32
comptime AHEAD = 8  # positions read together, so the GPU does not wait for them one by one
comptime SCORES = 2048  # scores that a block keeps at once, in its shared memory
comptime HIDDEN = Float32(-1e30)  # the score of a position that a token must not see


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS)))
@__name(t"attention_step_{HEAD}_{ROWS}")
def _kernel[
    HEAD: Int, SCALED: Bool, ROWS: Int, SINKS: Bool
](
    y: MutPointer[BFloat16, MutUntrackedOrigin],
    q: ImmPointer[BFloat16, ImmUntrackedOrigin],
    kv: ImmPointer[BFloat16, ImmUntrackedOrigin],
    tokens_arg: Int32,
    heads_arg: Int32,
    kv_heads_arg: Int32,
    max_len_arg: Int32,
    start_at: ImmPointer[Int64, ImmUntrackedOrigin],
    window_arg: Int32,
    sinks: ImmPointer[Float32, ImmUntrackedOrigin],
):
    """One block computes one head of ROWS new tokens in a row, which share every key and value it reads.

    It goes through the positions SPAN at a time and corrects the weights so far whenever a higher score turns up.
    With SINKS, each head has one more score to share its weights with, that of a position whose value is 0.
    """
    comptime SPAN = SCORES // ROWS
    var tid = Int(thread_idx.x)
    var lane = tid % 32
    var group = tid // 32
    var heads = Int(heads_arg)
    var head = Int(block_idx.x) % heads
    var first = Int(block_idx.x) // heads * ROWS
    var rows = min(ROWS, Int(tokens_arg) - first)  # those beyond are computed like the last one and not written
    var at = Int(start_at[unsafe_offset=0]) + first  # the first token's position
    var end = at + rows
    if end > Int(max_len_arg):
        return
    var window = Int(window_arg) if window_arg > 0 else Int(max_len_arg)
    var begin = max(0, at + 1 - window)
    var kv_heads = Int(kv_heads_arg)
    var stride = kv_heads * HEAD
    var keys = kv.unsafe_offset(head // (heads // kv_heads) * HEAD)  # neighbouring heads may share keys and values
    var values = keys.unsafe_offset(Int(max_len_arg) * stride)
    var score = unsafe_stack_allocation[SCORES, Float32, address_space=.shared]()
    var top = unsafe_stack_allocation[ROWS * WARPS, Float32, address_space=.shared]()
    var parts = unsafe_stack_allocation[WARPS * HEAD, Float32, address_space=.shared, alignment=16]()  # first the queries, at the end the warps' sums
    comptime assert ROWS <= WARPS, "the queries must fit in `parts`"

    comptime for r in range(ROWS):
        var query = q.unsafe_offset((min(first + r, first + rows - 1) * heads + head) * HEAD)
        for i in range(tid, HEAD, THREADS):
            parts[unsafe_offset=r * HEAD + i] = query[unsafe_offset=i].cast[DType.float32]()
    barrier()

    comptime PART = HEAD // 32
    var acc = SIMD[DType.float32, ROWS * PART](0)
    var total = SIMD[DType.float32, ROWS](0)
    var best = SIMD[DType.float32, ROWS](HIDDEN)
    comptime if SINKS:
        best = SIMD[DType.float32, ROWS](sinks[unsafe_offset=head])
        if group == 0:
            total = SIMD[DType.float32, ROWS](1)
    for p0 in range(begin, end, SPAN):
        var here = min(SPAN, end - p0)

        # 1. Each thread scores every 256th position.
        var high = SIMD[DType.float32, ROWS](HIDDEN)
        for p in range(tid, here, THREADS):
            var dot = SIMD[DType.float32, ROWS](0)
            comptime for i in range(HEAD // 8):
                var b = keys.unsafe_offset((p0 + p) * stride + 8 * i).unsafe_load[width=8, alignment=16]().cast[DType.float32]()
                comptime for r in range(ROWS):
                    comptime for half in range(2):
                        var a = parts.unsafe_offset(r * HEAD + 8 * i + 4 * half).unsafe_load[width=4, alignment=16]()
                        comptime for j in range(4):
                            dot[r] = a[j].fma(b[4 * half + j], dot[r])
            comptime if SCALED:
                dot /= sqrt(Float32(HEAD))
            comptime for r in range(ROWS):
                var seen = p0 + p <= at + r and p0 + p > at + r - window
                var s = dot[r] if seen else HIDDEN
                score[unsafe_offset=r * SPAN + p] = s
                high[r] = max(high[r], s)
        comptime for r in range(ROWS):
            var most = warp.max(high[r])
            if lane == 0:
                top[unsafe_offset=r * WARPS + group] = most
        barrier()
        comptime for r in range(ROWS):
            var most = best[r]
            comptime for w in range(WARPS):
                most = max(most, top[unsafe_offset=r * WARPS + w])
            var shrink = exp(best[r] - most)
            best[r] = most
            total[r] *= shrink
            comptime for i in range(PART):
                acc[r * PART + i] *= shrink
        for p in range(tid, here, THREADS):
            comptime for r in range(ROWS):
                score[unsafe_offset=r * SPAN + p] = exp(score[unsafe_offset=r * SPAN + p] - best[r])
        barrier()

        # 2. Each warp adds up every 8th position's values, weighted by exp(score). A thread takes HEAD / 32 of the values.
        for p1 in range(group, here, WARPS * AHEAD):
            comptime for j in range(AHEAD):
                var p = min(p1 + j * WARPS, here - 1)
                var v = values.unsafe_offset((p0 + p) * stride + PART * lane).unsafe_load[width=PART, alignment=2 * PART]().cast[DType.float32]()
                comptime for r in range(ROWS):
                    var weight = score[unsafe_offset=r * SPAN + p] if p1 + j * WARPS < here else Float32(0)
                    comptime for i in range(PART):
                        acc[r * PART + i] = v[i].fma(weight, acc[r * PART + i])
                    total[r] += weight
        barrier()

    # 3. Join the warps' parts. Dividing by the sum of the weights completes the softmax.
    comptime for r in range(ROWS):
        comptime for i in range(PART):
            parts[unsafe_offset=group * HEAD + PART * lane + i] = acc[r * PART + i]
        if lane == 0:
            top[unsafe_offset=group] = total[r]
        barrier()
        if r < rows:
            for i in range(tid, HEAD, THREADS):
                var out = Float32(0)
                var all = Float32(0)
                comptime for w in range(WARPS):
                    out += parts[unsafe_offset=w * HEAD + i]
                    all += top[unsafe_offset=w]
                y[unsafe_offset=((first + r) * heads + head) * HEAD + i] = (out / all).cast[DType.bfloat16]()
        barrier()


def _attend[
    HEAD: Int, SCALED: Bool, SINKS: Bool
](
    y: Some[Output & Tensor],
    q: Some[Input & Tensor],
    kv: Some[MutableInput & Tensor],
    start: Some[Input & Tensor],
    window: UInt32,
    sinks: ImmPointer[Float32, ImmUntrackedOrigin],
    ctx: DeviceContext,
) raises:
    comptime assert conforms_to(type_of(y), TileTensorable)
    comptime assert conforms_to(type_of(q), TileTensorable)
    comptime assert conforms_to(type_of(kv), TileTensorable)
    comptime assert conforms_to(type_of(start), TileTensorable)
    var q_t = q.to_tile_tensor[.bfloat16]()
    var kv_t = kv.to_tile_tensor[.bfloat16]()
    var tokens = Int(q_t.dim[0]())
    var heads = Int(q_t.dim[1]())
    var max_len = Int(kv_t.dim[1]())
    var kv_heads = Int(kv_t.dim[2]())
    comptime assert HEAD % 32 == 0, "the head size must be a multiple of 32"
    if Int(q_t.dim[2]()) != HEAD or Int(kv_t.dim[3]()) != HEAD or heads % kv_heads != 0:
        raise Error("attention: the shapes must be [tokens, heads, HEAD] and [2, positions, kv_heads, HEAD]")
    if tokens > max_len:
        raise Error("attention: too many positions")

    def send[ROWS: Int]() raises {imm}:
        ctx.enqueue_function[_kernel[HEAD, SCALED, ROWS, SINKS]](
            y.to_tile_tensor[.bfloat16]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            q_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            kv_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            Int32(tokens), Int32(heads), Int32(kv_heads), Int32(max_len),
            start.to_tile_tensor[.int64]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            Int32(Int(window)), sinks,
            grid_dim=(tokens + ROWS - 1) // ROWS * heads, block_dim=THREADS)

    if tokens == 1:
        send[1]()
    else:
        send[8]()


@extensibility.register("attention.step")
struct AttentionStep:
    """`q` is [tokens, heads, HEAD], `kv` is [2, positions, kv_heads, HEAD] with the new tokens' keys and values already stored from `start`.

    With fewer kv_heads than heads, neighbouring heads share them. SCALED divides the scores by the root of HEAD.
    A token sees the last `window` positions, itself included, or all of them when `window` is 0.
    `start` is in GPU memory, so a recorded step (Model.capture) can be replayed at another position. The caller keeps start + tokens within the cache.
    """

    @staticmethod
    def execute[HEAD: Int, SCALED: Bool](
        y: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[MutableInput & Tensor],
        start: Some[Input & Tensor],
        window: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q), TileTensorable)
        var unused = q.to_tile_tensor[.bfloat16]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]().unsafe_bitcast[Float32]()
        _attend[HEAD, SCALED, False](y, q, kv, start, window, unused, ctx)


@extensibility.register("attention.step_with_sinks")
struct AttentionStepWithSinks:
    """`attention.step` where each head also has a score for looking at nothing: `sinks` is [heads]."""

    @staticmethod
    def execute[HEAD: Int, SCALED: Bool](
        y: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[MutableInput & Tensor],
        start: Some[Input & Tensor],
        sinks: Some[Input & Tensor],
        window: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(sinks), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        var s = sinks.to_tile_tensor[.float32]()
        if Int(s.dim[0]()) != Int(q.to_tile_tensor[.bfloat16]().dim[1]()):
            raise Error("attention: one sink for each head")
        _attend[HEAD, SCALED, True](y, q, kv, start, window, s.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), ctx)


comptime STORE_THREADS = 256


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(STORE_THREADS)))
@__name("attention_store")
def _store_kernel(
    kv: MutPointer[BFloat16, MutUntrackedOrigin],
    k: ImmPointer[BFloat16, ImmUntrackedOrigin],
    v: ImmPointer[BFloat16, ImmUntrackedOrigin],
    start_at: ImmPointer[Int64, ImmUntrackedOrigin],
    tokens: Int32,
    row_arg: Int32,
    max_len_arg: Int32,
):
    var row = Int(row_arg)
    var start = Int(start_at[unsafe_offset=0])
    if start + Int(tokens) > Int(max_len_arg):
        return
    var i = 8 * (Int(block_idx.x) * STORE_THREADS + Int(thread_idx.x))
    if i < Int(tokens) * row:
        var to = kv.unsafe_offset(start * row + i)
        to.unsafe_store[width=8, alignment=16](0, k.unsafe_offset(i).unsafe_load[width=8, alignment=16]())
        to.unsafe_offset(Int(max_len_arg) * row).unsafe_store[width=8, alignment=16](0, v.unsafe_offset(i).unsafe_load[width=8, alignment=16]())


@extensibility.register("attention.store")
struct AttentionStore:
    """Writes the new tokens' keys and values ([tokens, kv_heads, HEAD] each) into `kv` ([2, positions, kv_heads, HEAD]) from position `start`, read on the GPU."""

    @staticmethod
    def execute(
        kv: Some[MutableInput & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        start: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(kv), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(v), TileTensorable)
        comptime assert conforms_to(type_of(start), TileTensorable)
        var kv_t = kv.to_tile_tensor[.bfloat16]()
        var k_t = k.to_tile_tensor[.bfloat16]()
        var tokens = Int(k_t.dim[0]())
        var row = Int(k_t.dim[1]()) * Int(k_t.dim[2]())
        if row != Int(kv_t.dim[2]()) * Int(kv_t.dim[3]()) or row % 8 != 0:
            raise Error("attention: the keys do not fit the cache")
        ctx.enqueue_function[_store_kernel](
            kv_t.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            k_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            v.to_tile_tensor[.bfloat16]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            start.to_tile_tensor[.int64]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            Int32(tokens), Int32(row), Int32(Int(kv_t.dim[1]())),
            grid_dim=(tokens * row // 8 + STORE_THREADS - 1) // STORE_THREADS, block_dim=STORE_THREADS)
