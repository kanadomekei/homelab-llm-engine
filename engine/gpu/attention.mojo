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
comptime HEAD = 128  # values per head
comptime MAX_LEN = 2048  # most positions: their scores must fit in the block's shared memory
comptime AHEAD = 8  # positions read together, so the GPU does not wait for them one by one


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS)))
@__name("attention_step")
def _kernel(
    y: MutPointer[BFloat16, MutUntrackedOrigin],
    q: ImmPointer[BFloat16, ImmUntrackedOrigin],
    kv: ImmPointer[BFloat16, ImmUntrackedOrigin],
    heads_arg: Int32,
    max_len_arg: Int32,
    start_arg: Int32,
):
    """One block computes one head of one new token."""
    var tid = Int(thread_idx.x)
    var lane = tid % 32
    var group = tid // 32
    var heads = Int(heads_arg)
    var block = Int(block_idx.x)
    var row = block // heads
    var used = Int(start_arg) + row + 1  # a token sees itself and everything before it
    var keys = kv.unsafe_offset(block % heads * HEAD)
    var values = keys.unsafe_offset(Int(max_len_arg) * heads * HEAD)
    var query = q.unsafe_offset(block * HEAD)
    var score = unsafe_stack_allocation[MAX_LEN, Float32, address_space=.shared]()
    var top = unsafe_stack_allocation[WARPS, Float32, address_space=.shared]()
    var sums = unsafe_stack_allocation[WARPS, Float32, address_space=.shared]()
    var parts = unsafe_stack_allocation[WARPS * HEAD, Float32, address_space=.shared]()

    # 1. Each thread scores every 256th position.
    var best = Float32(-1e30)
    for p in range(tid, used, THREADS):
        var dot = Float32(0)
        comptime for i in range(HEAD // 8):
            var a = query.unsafe_offset(8 * i).unsafe_load[width=8, alignment=16]().cast[DType.float32]()
            var b = keys.unsafe_offset(p * heads * HEAD + 8 * i).unsafe_load[width=8, alignment=16]().cast[DType.float32]()
            comptime for j in range(8):
                dot += a[j] * b[j]
        dot /= sqrt(Float32(HEAD))
        score[unsafe_offset=p] = dot
        best = max(best, dot)
    best = warp.max(best)
    if lane == 0:
        top[unsafe_offset=group] = best
    barrier()
    comptime for w in range(WARPS):
        best = max(best, top[unsafe_offset=w])

    # 2. Each warp adds up every 8th position's values, weighted by exp(score). A thread takes four of the 128 values.
    var acc = SIMD[DType.float32, 4](0)
    var total = Float32(0)
    for first in range(group, used, WARPS * AHEAD):
        comptime for j in range(AHEAD):
            var p = first + j * WARPS
            var here = min(p, used - 1)
            var v = values.unsafe_offset(here * heads * HEAD + 4 * lane).unsafe_load[width=4, alignment=8]().cast[DType.float32]()
            var weight = exp(score[unsafe_offset=here] - best) if p < used else Float32(0)
            acc += weight * v
            total += weight
    comptime for i in range(4):
        parts[unsafe_offset=group * HEAD + 4 * lane + i] = acc[i]
    if lane == 0:
        sums[unsafe_offset=group] = total
    barrier()

    # 3. Join the warps' parts. Dividing by the sum of the weights completes the softmax.
    if tid < HEAD:
        var out = Float32(0)
        var all = Float32(0)
        comptime for w in range(WARPS):
            out += parts[unsafe_offset=w * HEAD + tid]
            all += sums[unsafe_offset=w]
        y[unsafe_offset=block * HEAD + tid] = (out / all).cast[DType.bfloat16]()


@extensibility.register("attention.step")
struct AttentionStep:
    """`q` is [tokens, heads, 128], `kv` is [2, positions, heads, 128] with the new tokens' keys and values already stored from `start`."""

    @staticmethod
    def execute(
        y: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[MutableInput & Tensor],
        start: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(kv), TileTensorable)
        var q_t = q.to_tile_tensor[.bfloat16]()
        var kv_t = kv.to_tile_tensor[.bfloat16]()
        var tokens = Int(q_t.dim[0]())
        var heads = Int(q_t.dim[1]())
        var max_len = Int(kv_t.dim[1]())
        if Int(q_t.dim[2]()) != HEAD or Int(kv_t.dim[3]()) != HEAD or Int(kv_t.dim[2]()) != heads:
            raise Error("attention: the shapes must be [tokens, heads, 128] and [2, positions, heads, 128]")
        if max_len > MAX_LEN or Int(start) + tokens > max_len:
            raise Error("attention: too many positions")
        ctx.enqueue_function[_kernel](
            y.to_tile_tensor[.bfloat16]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            q_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            kv_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            Int32(heads), Int32(max_len), Int32(Int(start)),
            grid_dim=tokens * heads, block_dim=THREADS)
