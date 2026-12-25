"""`delta.step`: linear attention with a memory of fixed size (Gated DeltaNet), as in Qwen3.6 and Qwen4.

Ordinary attention keeps every token's key and value and compares a new query with all of them. Here each head keeps one matrix S,
which answers a query q with S q, however long the text is. For every new token, with key k and value v:

1. S fades: S = decay * S.
2. S learns to answer k with v: S = S + beta * (v - S k) k^T. What it knew already changes nothing.
3. The answer is S q.

The rows of S do not need each other, so a few threads (SHARE) take one row, keep it in registers, and walk through all tokens.
The formula is that of `torch_recurrent_gated_delta_rule` in Hugging Face Transformers (Apache License v2.0).
"""

import extensibility
import max.gpu.primitives.warp as warp
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.math import exp, log, sqrt
from std.utils import StaticTuple

comptime D = 128  # numbers in a head: a query, a key, a value, and a row of S
comptime KEYS = 16  # heads with queries and keys of their own; the others use them in turn, 0 to 15 and again, as GGUF files order them
comptime HEADS = 32
comptime THREADS = 128
comptime SHARE = 4  # threads that share a row of S
comptime PAST = 3  # each number is mixed with those of this many tokens before
comptime MIXED = (2 * KEYS + HEADS) * D  # a token's queries, keys and values
comptime IN = MIXED + HEADS * D + 2 * HEADS  # and the output's gates, then for each head a number for beta and one for decay
comptime READY = MIXED + 2 * HEADS  # floats of working space for each token: queries, keys, values, decays, betas
comptime STATE = HEADS * D * D  # floats in all heads' matrices
comptime EXTRA = 2 * HEADS + D + 1  # `extra`: each head's rate and bias for decay, the weights of the answers' norm, its epsilon


@always_inline
def _silu(x: SIMD[DType.float32, _]) -> type_of(x):
    return x / (1 + exp(-x))


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS)))
@__name("delta_mix")
def _mix_kernel(
    ready: MutPointer[Float32, MutUntrackedOrigin],
    x: ImmPointer[BFloat16, ImmUntrackedOrigin],
    window: ImmPointer[Float32, ImmUntrackedOrigin],
    mix: ImmPointer[Float32, ImmUntrackedOrigin],
    extra: ImmPointer[Float32, ImmUntrackedOrigin],
    start: ImmPointer[Int64, ImmUntrackedOrigin],
    tokens: Int32,
):
    """Each warp makes one head's query, key or value of one token, from this token's and the last three's; one more makes decays and betas."""
    comptime PARTS = MIXED // D + 1
    var work = Int(block_idx.x) * (THREADS // 32) + Int(thread_idx.x) // 32
    var lane = Int(thread_idx.x) % 32
    var token = work // PARTS
    if token >= Int(tokens):
        return
    var part = work % PARTS
    var to = ready.unsafe_offset(token * READY)
    if part == PARTS - 1:
        var row = x.unsafe_offset(token * IN + MIXED + HEADS * D + lane)
        var a = row[unsafe_offset=HEADS].cast[DType.float32]() + extra[unsafe_offset=HEADS + lane]
        var soft = a if a > 20 else log(1 + exp(a))
        to[unsafe_offset=MIXED + lane] = exp(-extra[unsafe_offset=lane] * soft)
        to[unsafe_offset=MIXED + HEADS + lane] = 1 / (1 + exp(-row[unsafe_offset=0].cast[DType.float32]()))
        return
    var at = part * D + 4 * lane
    var sum = SIMD[DType.float32, 4](0)
    comptime for back in range(PAST + 1):
        var from_token = token - PAST + back
        var old = SIMD[DType.float32, 4](0)
        if from_token >= 0:
            old = x.unsafe_offset(from_token * IN + at).unsafe_load[width=4, alignment=8]().cast[DType.float32]()
        elif start[unsafe_offset=0] > 0:
            old = window.unsafe_offset((from_token + PAST) * MIXED + at).unsafe_load[width=4, alignment=16]()
        sum = old.fma(mix.unsafe_offset(back * MIXED + at).unsafe_load[width=4, alignment=16](), sum)
    sum = _silu(sum)
    if part < 2 * KEYS:  # queries and keys get length one; queries are then divided by sqrt(D)
        var by = 1 / sqrt(warp.sum((sum * sum).reduce_add()) + 1e-6)
        sum *= by / sqrt(Float32(D)) if part < KEYS else by
    to.unsafe_offset(at).unsafe_store[width=4, alignment=16](0, sum)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(D * SHARE)))
@__name("delta_walk")
def _walk_kernel(
    ready: MutPointer[Float32, MutUntrackedOrigin],
    state: MutPointer[Float32, MutUntrackedOrigin],
    start: ImmPointer[Int64, ImmUntrackedOrigin],
    tokens: Int32,
):
    """Block h goes through all tokens for head h. SHARE threads next to each other keep one row of its matrix in their registers.

    The answers take the values' place in `ready`. A thread's numbers are four in a row, then those of its neighbours. In `state` the
    pieces of four that the block's threads read at the same time lie next to each other.
    """
    comptime MINE = D // SHARE  # numbers of a row that a thread keeps
    var head = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var row = tid // SHARE
    var part = tid % SHARE
    var mine = state.unsafe_offset(head * D * D + tid * 4)
    var s = SIMD[DType.float32, MINE](0)
    if start[unsafe_offset=0] > 0:
        comptime for j in range(MINE // 4):
            s = s.insert[offset=4 * j](mine.unsafe_offset(j * 4 * D * SHARE).unsafe_load[width=4, alignment=16]())
    for token in range(Int(tokens)):
        var at = ready.unsafe_offset(token * READY)
        var q = at.unsafe_offset(head % KEYS * D + 4 * part)
        var k = q.unsafe_offset(KEYS * D)
        var decay = at[unsafe_offset=MIXED + head]
        var beta = at[unsafe_offset=MIXED + HEADS + head]
        var known = SIMD[DType.float32, 4](0)  # s k, s q and k q
        var asked = SIMD[DType.float32, 4](0)
        var alike = SIMD[DType.float32, 4](0)
        comptime for j in range(MINE // 4):
            var some = s.slice[4, offset=4 * j]()
            var key = k.unsafe_offset(4 * SHARE * j).unsafe_load[width=4, alignment=16]()
            var query = q.unsafe_offset(4 * SHARE * j).unsafe_load[width=4, alignment=16]()
            known = some.fma(key, known)
            asked = some.fma(query, asked)
            alike = key.fma(query, alike)
        var sums = SIMD[DType.float32, 4](known.reduce_add(), asked.reduce_add(), alike.reduce_add(), 0)
        comptime for step in range(3):  # up to 8
            comptime if SHARE > 1 << step:
                comptime for i in range(3):
                    sums[i] += warp.shuffle_xor(sums[i], UInt32(1 << step))
        var value = at.unsafe_offset(2 * KEYS * D + head * D + row)
        var new = beta * (value[unsafe_offset=0] - decay * sums[0])
        if part == 0:
            value[unsafe_offset=0] = decay * sums[1] + new * sums[2]
        comptime for j in range(MINE // 4):
            var key = k.unsafe_offset(4 * SHARE * j).unsafe_load[width=4, alignment=16]()
            s = s.insert[offset=4 * j](key.fma(new, decay * s.slice[4, offset=4 * j]()))
    comptime for j in range(MINE // 4):
        mine.unsafe_offset(j * 4 * D * SHARE).unsafe_store[width=4, alignment=16](0, s.slice[4, offset=4 * j]())


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS)))
@__name(t"delta_end_{SIGMOID}")
def _end_kernel[
    SIGMOID: Bool
](
    y: MutPointer[BFloat16, MutUntrackedOrigin],
    ready: ImmPointer[Float32, ImmUntrackedOrigin],
    x: ImmPointer[BFloat16, ImmUntrackedOrigin],
    window: MutPointer[Float32, MutUntrackedOrigin],
    extra: ImmPointer[Float32, ImmUntrackedOrigin],
    start: ImmPointer[Int64, ImmUntrackedOrigin],
    tokens_arg: Int32,
):
    """Each warp brings one head's answer to length one a number and lets as much of it through as the gate says.

    The first warps keep the last three tokens' numbers for the next step.
    """
    var tokens = Int(tokens_arg)
    var work = Int(block_idx.x) * (THREADS // 32) + Int(thread_idx.x) // 32
    var lane = Int(thread_idx.x) % 32
    if work < MIXED // D:
        var at = work * D + 4 * lane
        comptime for i in range(PAST):  # from the oldest on, so that none is overwritten before it has moved
            var token = tokens - PAST + i
            var some = SIMD[DType.float32, 4](0)
            if token >= 0:
                some = x.unsafe_offset(token * IN + at).unsafe_load[width=4, alignment=8]().cast[DType.float32]()
            elif start[unsafe_offset=0] > 0:
                some = window.unsafe_offset((token + PAST) * MIXED + at).unsafe_load[width=4, alignment=16]()
            window.unsafe_offset(i * MIXED + at).unsafe_store[width=4, alignment=16](0, some)
        return
    work -= MIXED // D
    if work >= tokens * HEADS:
        return
    var token = work // HEADS
    var at = work % HEADS * D + 4 * lane
    var a = ready.unsafe_offset(token * READY + 2 * KEYS * D + at).unsafe_load[width=4, alignment=16]()
    var by = 1 / sqrt(warp.sum((a * a).reduce_add()) / D + extra[unsafe_offset=EXTRA - 1])
    var gate = x.unsafe_offset(token * IN + MIXED + at).unsafe_load[width=4, alignment=8]().cast[DType.float32]()
    var weights = extra.unsafe_offset(2 * HEADS + 4 * lane).unsafe_load[width=4, alignment=16]()
    var open = 1 / (1 + exp(-gate)) if SIGMOID else _silu(gate)
    y.unsafe_offset(token * HEADS * D + at).unsafe_store[width=4, alignment=8](0, (a * by * weights * open).cast[DType.bfloat16]())


@extensibility.register("delta.step")
struct DeltaStep:
    """`x` [tokens, IN] is the product with the layer's first matrix; `y` [tokens, HEADS * D] goes to its last one.

    `memory` [STATE + PAST * MIXED] is that of the conversation: the heads' matrices, then the last tokens' numbers. At `start` 0 it
    counts as empty. It cannot go back: to read on from an earlier position, it must be as it was there.
    `mix` [PAST + 1, MIXED]: how each number is mixed with the last tokens', the oldest first. `ready` is working space.
    What a gate lets through: its sigmoid with SIGMOID, else its SiLU.
    """

    @staticmethod
    def execute[SIGMOID: Bool](
        y: Some[Output & Tensor],
        ready: Some[Output & Tensor],
        x: Some[Input & Tensor],
        memory: Some[MutableInput & Tensor],
        mix: Some[Input & Tensor],
        extra: Some[Input & Tensor],
        start: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(ready), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(memory), TileTensorable)
        comptime assert conforms_to(type_of(mix), TileTensorable)
        comptime assert conforms_to(type_of(extra), TileTensorable)
        comptime assert conforms_to(type_of(start), TileTensorable)
        var y_t = y.to_tile_tensor[.bfloat16]()
        var ready_t = ready.to_tile_tensor[.float32]()
        var x_t = x.to_tile_tensor[.bfloat16]()
        var memory_t = memory.to_tile_tensor[.float32]()
        var mix_t = mix.to_tile_tensor[.float32]()
        var extra_t = extra.to_tile_tensor[.float32]()
        var tokens = Int(x_t.dim[0]())
        var fits = Int(x_t.dim[1]()) == IN and Int(y_t.dim[1]()) == HEADS * D and Int(ready_t.dim[1]()) == READY and Int(extra_t.dim[0]()) == EXTRA
        fits = fits and Int(memory_t.dim[0]()) == STATE + PAST * MIXED and Int(mix_t.dim[0]()) == PAST + 1 and Int(mix_t.dim[1]()) == MIXED
        if not fits:
            raise Error("delta.step: shapes do not fit")
        var ready_p = ready_t.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var x_p = x_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
        var state_p = memory_t.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var window_p = state_p.unsafe_offset(STATE)
        var extra_p = extra_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
        var start_p = start.to_tile_tensor[.int64]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
        comptime WARPS = THREADS // 32
        ctx.enqueue_function[_mix_kernel](
            ready_p, x_p, window_p.as_imm(), mix_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), extra_p, start_p, Int32(tokens),
            grid_dim=(tokens * (MIXED // D + 1) + WARPS - 1) // WARPS, block_dim=THREADS)
        ctx.enqueue_function[_walk_kernel](
            ready_p, state_p, start_p, Int32(tokens), grid_dim=HEADS, block_dim=D * SHARE)
        ctx.enqueue_function[_end_kernel[SIGMOID]](
            y_t.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), ready_p.as_imm(), x_p, window_p, extra_p, start_p, Int32(tokens),
            grid_dim=(MIXED // D + tokens * HEADS + WARPS - 1) // WARPS, block_dim=THREADS)
