"""An LRU expert cache: finds the experts a step needs and copies the missing ones into VRAM.

All expert weights live in pinned host memory. The GPU holds a pool with fewer slots per layer.

- `expert_cache.fetch`: finds and copies, for one pool of plain bytes that all layers share (the simplest form).
- `expert_cache.linear`: an ordinary product with 8-bit or 4-bit weights, for the parts that are not experts.
- `expert_cache.moe`: finds, then copies while it computes the experts' output (what the engine uses).
  Here one layer's experts are two matrices, each with its own pool. Their weights are bfloat16 like the tokens, or
  8-bit whole numbers with one scale per output row; those scales are small, so all of them stay in VRAM.
  Or 4 bits, as in GGUF's Q4_0: a matrix is [n, k / 2] bytes, the first 16 of 32 weights in the low halves, then
  [n, k / 32] float16 scales. Both parts are copied together. Its dtype is uint8.

The GPU work has two parts:

1. resolve: marks the experts in use, finds them in the slot table, and gives each missing
   expert the least recently used slot that this call does not need.
2. copy: reads each missing expert straight from pinned host memory into its slot.

The CPU never waits for the GPU.
If a call needs more distinct experts than there are slots, `moe` works in passes: first the experts already in VRAM
and as many new ones as fit, then the rest in their place. `fetch` cannot do that: it changes nothing, returns -1 for
every slot, and counts the call in the state's OVERFLOW.

The design follows `max/kernels/src/kv_cache/hisparse.mojo` in modular/modular, Copyright (c) 2026, Modular Inc.,
and the product in `expert_cache.moe` follows `max/kernels/src/linalg/grouped_gemv.mojo` there. Both are
licensed under the Apache License v2.0 with LLVM Exceptions. This file is under the same license; see LICENSE.
"""

import extensibility
import max.gpu.primitives.warp as warp
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.sync import barrier
from std.math import exp, round
from std.memory import bitcast, unsafe_stack_allocation
from std.sys import inlined_assembly
from std.sys.info import size_of
from std.utils import StaticTuple

comptime MAX_EXPERTS = 128
"""Most experts, and most slots, per layer. Also the resolve kernel's thread count."""

# Layout of one layer's Int32 state row. All zero means an empty cache. N is MAX_EXPERTS. The same as in engine/cache.py.
comptime OWNER = 0  # [N] expert held by each slot, plus one; 0 = empty
comptime STAMP = MAX_EXPERTS  # [N] call number that last used each slot
comptime CLOCK = 2 * MAX_EXPERTS  # calls so far
comptime MISSES = CLOCK + 1  # misses queued by the last call
comptime OVERFLOW = CLOCK + 2  # calls refused so far
comptime TOTAL_NEED = CLOCK + 3  # distinct experts requested so far
comptime TOTAL_MISS = CLOCK + 4  # misses so far
comptime USED = CLOCK + 5  # how many slots the last call uses
comptime MISS_SLOT = CLOCK + 8  # [N] slot filled by each miss
comptime MISS_EXPERT = MISS_SLOT + MAX_EXPERTS  # [N] expert of each miss
comptime USED_SLOT = MISS_EXPERT + MAX_EXPERTS  # [N] the slots the last call uses
comptime PENDING = USED_SLOT + MAX_EXPERTS  # [N] 1 for the experts left to the next pass
comptime STATE_WIDTH = PENDING + MAX_EXPERTS


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MAX_EXPERTS)))
@__name(t"expert_cache_resolve_{PASSES}")
def _resolve_kernel[
    PASSES: Bool
](
    slots_out: MutPointer[Int32, MutUntrackedOrigin],
    experts: ImmPointer[Int32, ImmUntrackedOrigin],
    state: MutPointer[Int32, MutUntrackedOrigin],
    count_arg: Int32,
    num_experts_arg: Int32,
    num_slots_arg: Int32,
    turn: Int32,
):
    # One block of MAX_EXPERTS threads. Thread t looks after expert t and slot t.
    # With PASSES, `experts` is not a list of experts but the first row of each expert's tokens, and `turn` counts the passes.
    var t = Int(thread_idx.x)
    var count = Int(count_arg)
    var num_experts = Int(num_experts_arg)
    var num_slots = Int(num_slots_arg)
    var need = unsafe_stack_allocation[MAX_EXPERTS, Int32, address_space=.shared]()
    var where_is = unsafe_stack_allocation[MAX_EXPERTS, Int32, address_space=.shared]()
    var age = unsafe_stack_allocation[MAX_EXPERTS, Int32, address_space=.shared]()
    var victim = unsafe_stack_allocation[MAX_EXPERTS, Int32, address_space=.shared]()
    var bad = unsafe_stack_allocation[1, Int32, address_space=.shared]()

    need[unsafe_offset=t] = 0
    where_is[unsafe_offset=t] = -1
    victim[unsafe_offset=t] = -1
    if t == 0:
        bad[unsafe_offset=0] = 0
    var owner = Int32(0)
    if t < num_slots:
        owner = state[unsafe_offset=OWNER + t]
    var clock = state[unsafe_offset=CLOCK] + 1
    barrier()

    # 1. Mark the experts in use. Threads may write the same value to the same place.
    comptime if PASSES:
        if t < num_experts:
            if turn == 0:
                need[unsafe_offset=t] = Int32(1) if experts[unsafe_offset=t + 1] > experts[unsafe_offset=t] else Int32(0)
            else:
                need[unsafe_offset=t] = state[unsafe_offset=PENDING + t]
    else:
        for i in range(t, count, MAX_EXPERTS):
            var e = Int(experts[unsafe_offset=i])
            if e < 0 or e >= num_experts:
                bad[unsafe_offset=0] = 1
            else:
                need[unsafe_offset=e] = 1
    barrier()

    # 2. Hits. A slot's age is its last use, or -1 when this call must not evict it.
    var my_age = Int32(-1)
    if t < num_slots:
        if owner > 0 and need[unsafe_offset=Int(owner) - 1] == 1:
            where_is[unsafe_offset=Int(owner) - 1] = Int32(t)
        else:
            my_age = state[unsafe_offset=STAMP + t]
    age[unsafe_offset=t] = my_age
    barrier()

    # 3. Number the misses by expert and the evictable slots from oldest to newest.
    var needed = 0
    var misses = 0
    var miss_rank = 0
    var slot_rank = 0
    var need_rank = 0
    for j in range(MAX_EXPERTS):
        if need[unsafe_offset=j] == 1:
            needed += 1
            if where_is[unsafe_offset=j] < 0:
                misses += 1
                if j < t:
                    miss_rank += 1
            elif j < t:
                need_rank += 1
        var other = age[unsafe_offset=j]
        if other >= 0 and (other < my_age or (other == my_age and j < t)):
            slot_rank += 1
    var refused = not PASSES and (needed > num_slots or bad[unsafe_offset=0] == 1)
    var room = num_slots - (needed - misses)  # the hits keep their slots
    var is_miss = need[unsafe_offset=t] == 1 and where_is[unsafe_offset=t] < 0
    var waits = is_miss and miss_rank >= room  # only with PASSES
    is_miss = is_miss and not waits
    need_rank += min(miss_rank, room)
    barrier()
    if my_age >= 0:
        victim[unsafe_offset=slot_rank] = Int32(t)
    barrier()

    if refused:
        for i in range(t, count, MAX_EXPERTS):
            slots_out[unsafe_offset=i] = -1
        if t == 0:
            state[unsafe_offset=MISSES] = 0
            state[unsafe_offset=USED] = 0
            state[unsafe_offset=OVERFLOW] = state[unsafe_offset=OVERFLOW] + 1
        return

    # 4. Give each miss a slot, queue its copy, and stamp every slot in use.
    if t < num_slots and my_age < 0:
        state[unsafe_offset=STAMP + t] = clock
    if is_miss:
        var slot = victim[unsafe_offset=miss_rank]
        where_is[unsafe_offset=t] = slot
        state[unsafe_offset=OWNER + Int(slot)] = Int32(t + 1)
        state[unsafe_offset=STAMP + Int(slot)] = clock
        state[unsafe_offset=MISS_SLOT + miss_rank] = slot
        state[unsafe_offset=MISS_EXPERT + miss_rank] = Int32(t)
    if need[unsafe_offset=t] == 1 and not waits:
        state[unsafe_offset=USED_SLOT + need_rank] = where_is[unsafe_offset=t]
    comptime if PASSES:
        state[unsafe_offset=PENDING + t] = Int32(1) if waits else Int32(0)
    if t == 0:
        misses = min(misses, room)
        state[unsafe_offset=CLOCK] = clock
        state[unsafe_offset=MISSES] = Int32(misses)
        state[unsafe_offset=USED] = Int32(num_slots - room + misses)
        if turn == 0:
            state[unsafe_offset=TOTAL_NEED] = state[unsafe_offset=TOTAL_NEED] + Int32(needed)
        state[unsafe_offset=TOTAL_MISS] = state[unsafe_offset=TOTAL_MISS] + Int32(misses)
    barrier()

    # 5. Return the slot of every requested expert.
    comptime if not PASSES:
        for i in range(t, count, MAX_EXPERTS):
            slots_out[unsafe_offset=i] = where_is[unsafe_offset=Int(experts[unsafe_offset=i])]


comptime COPY_BLOCK = 256
comptime COPY_GRID = 16
"""Blocks reading at once. More is slower: with 256, too many reads compete for the PCIe link (research/transfer)."""


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(COPY_BLOCK)))
@__name("expert_cache_copy")
def _copy_kernel(
    pool: MutPointer[UInt8, MutUntrackedOrigin],
    host: ImmPointer[UInt8, ImmUntrackedOrigin],
    state: ImmPointer[Int32, ImmUntrackedOrigin],
    expert_bytes_arg: Int64,
):
    # The threads share out the 16-byte pieces of all queued experts, laid end to end.
    var pieces = Int(expert_bytes_arg) // 16
    var total = Int(state[unsafe_offset=MISSES]) * pieces
    var piece = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var step = Int(grid_dim.x) * Int(block_dim.x)
    while piece < total:
        var m = piece // pieces
        var at = 16 * (piece - m * pieces)
        var slot = Int(state[unsafe_offset=MISS_SLOT + m])
        var expert = Int(state[unsafe_offset=MISS_EXPERT + m])
        var data = host.unsafe_offset(expert * 16 * pieces + at).unsafe_load[
            width=16, alignment=16
        ]()
        pool.unsafe_offset(slot * 16 * pieces + at).unsafe_store[width=16, alignment=16](0, data)
        piece += step


def _resolve[
    PASSES: Bool = False
](
    slots: MutPointer[Int32, _],
    experts: ImmPointer[Int32, _],
    state_row: MutPointer[Int32, _],
    count: Int,
    num_experts: Int,
    num_slots: Int,
    ctx: DeviceContext,
    turn: Int = 0,
) raises:
    if num_slots > MAX_EXPERTS or num_experts > MAX_EXPERTS:
        raise Error("expert_cache: at most ", MAX_EXPERTS, " experts and slots per layer")
    ctx.enqueue_function[_resolve_kernel[PASSES]](
        slots.unsafe_origin_cast[MutUntrackedOrigin](),
        experts.unsafe_origin_cast[ImmUntrackedOrigin](),
        state_row.unsafe_origin_cast[MutUntrackedOrigin](),
        Int32(count),
        Int32(num_experts),
        Int32(num_slots),
        Int32(turn),
        grid_dim=1,
        block_dim=MAX_EXPERTS,
    )


def _copy(
    pool: MutPointer[UInt8, _],
    host: ImmPointer[UInt8, _],
    state_row: ImmPointer[Int32, _],
    expert_bytes: Int,
    ctx: DeviceContext,
) raises:
    if expert_bytes % 16 != 0:
        raise Error("expert_cache: expert size must be a multiple of 16 bytes")
    ctx.enqueue_function[_copy_kernel](
        pool.unsafe_origin_cast[MutUntrackedOrigin](),
        host.unsafe_origin_cast[ImmUntrackedOrigin](),
        state_row.unsafe_origin_cast[ImmUntrackedOrigin](),
        Int64(expert_bytes),
        grid_dim=COPY_GRID,
        block_dim=COPY_BLOCK,
    )


@extensibility.register("expert_cache.fetch")
struct ExpertCacheFetch:
    @staticmethod
    def execute(
        slots: Some[Output & Tensor],
        experts: Some[Input & Tensor],
        state: Some[MutableInput & Tensor],
        pool: Some[MutableInput & Tensor],
        host: Some[Input & Tensor],
        layer: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(slots), TileTensorable)
        comptime assert conforms_to(type_of(experts), TileTensorable)
        comptime assert conforms_to(type_of(state), TileTensorable)
        comptime assert conforms_to(type_of(pool), TileTensorable)
        comptime assert conforms_to(type_of(host), TileTensorable)
        comptime assert type_of(experts).rank == 2, "experts must be [tokens, k]"
        comptime assert type_of(state).rank == 2, "state must be [layers, STATE_WIDTH]"
        comptime assert type_of(pool).rank == 3, "pool must be [layers, slots, bytes]"
        comptime assert type_of(host).rank == 3, "host must be [layers, experts, bytes]"
        comptime assert ctx.target.is_gpu(), "expert_cache.fetch runs on the GPU"

        var experts_t = experts.to_tile_tensor[.int32]()
        var state_t = state.to_tile_tensor[.int32]()
        var pool_t = pool.to_tile_tensor[.uint8]()
        var host_t = host.to_tile_tensor[.uint8]()
        var l = Int(layer)
        var num_slots = Int(pool_t.dim[1]())
        var num_experts = Int(host_t.dim[1]())
        var size = Int(pool_t.dim[2]())
        if Int(host_t.dim[2]()) != size:
            raise Error("expert_cache: pool and host expert sizes differ")
        if Int(state_t.dim[1]()) != STATE_WIDTH:
            raise Error("expert_cache: state must be ", STATE_WIDTH, " wide")
        if (
            l >= Int(pool_t.dim[0]())
            or l >= Int(host_t.dim[0]())
            or l >= Int(state_t.dim[0]())
        ):
            raise Error("expert_cache: layer ", l, " is out of range")
        var count = Int(experts_t.dim[0]()) * Int(experts_t.dim[1]())
        if count == 0:
            return

        var state_row = state_t.unsafe_ptr().unsafe_offset(l * STATE_WIDTH)
        _resolve(
            slots.to_tile_tensor[.int32]().unsafe_ptr(),
            experts_t.unsafe_ptr().as_imm(),
            state_row,
            count,
            num_experts,
            num_slots,
            ctx,
        )
        _copy(
            pool_t.unsafe_ptr().unsafe_offset(l * num_slots * size),
            host_t.unsafe_ptr().as_imm().unsafe_offset(l * num_experts * size),
            state_row.as_imm(),
            size,
            ctx,
        )


def _pool_bytes[
    T: Tensor
](pool: T, host: Some[Tensor], num_slots: Int, num_experts: Int) raises -> Int:
    """Checks one pool against its host copy and returns the bytes per expert."""
    comptime assert conforms_to(T, TileTensorable)
    comptime assert conforms_to(type_of(host), TileTensorable)
    comptime assert T.rank == 3 and type_of(host).rank == 3, "pool and host must be [slots or experts, out, in]"
    comptime assert T.dtype == type_of(host).dtype, "pool and host must have the same dtype"
    var p = pool.to_tile_tensor[T.dtype]()
    var h = host.to_tile_tensor[T.dtype]()
    var size = Int(p.dim[1]()) * Int(p.dim[2]()) * size_of[Scalar[T.dtype]]()
    if (
        Int(p.dim[0]()) != num_slots
        or Int(h.dim[0]()) != num_experts
        or Int(h.dim[1]()) != Int(p.dim[1]())
        or Int(h.dim[2]()) != Int(p.dim[2]())
    ):
        raise Error("expert_cache: pool and host shapes do not match")
    return size


comptime MOE_THREADS = 128
comptime MOE_COPY_BLOCKS = COPY_GRID * COPY_BLOCK // MOE_THREADS  # as many reading threads as in _copy
comptime MOE_TILE = 32  # output columns per block
comptime LINEAR_ROWS = 8  # tokens per block in expert_cache.linear
comptime SHARED_ROWS = 4  # tokens that share each weight they read. One token alone gets kernels of its own, which need fewer registers
comptime MOE_COLUMNS = MOE_TILE // (MOE_THREADS // 32)  # output columns per warp
comptime MOE_MAX_FFN = 1024  # most values between an expert's two matrices


@always_inline
def _matrix_bytes[W: DType](weights: Int) -> Int:
    """4-bit weights take 18 bytes for every 32."""
    return weights // 16 * 9 if W == DType.uint8 else weights * size_of[Scalar[W]]()


@always_inline
def _swiglu[GELU: Bool](x: SIMD[DType.float32, 8], up: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    comptime if GELU:  # the tanh form; tanh(a) = 1 - 2 / (exp(2a) + 1)
        return x * (1 - 1 / (exp(1.5957691216057308 * (x + 0.044715 * x * x * x)) + 1)) * up
    return x / (1 + exp(-x)) * up


@always_inline
def _gemv_block[
    dtype: DType, W: DType, S: DType, //, ROWS: Int, SWIGLU: Bool, GELU: Bool = False
](
    dst: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    src: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    matrix: ImmPointer[Scalar[W], ImmUntrackedOrigin],
    scales: ImmPointer[Scalar[S], ImmUntrackedOrigin],
    start: Int,
    rows: Int,
    tile: Int,
    n: Int,
    k: Int,
    ready: MutPointer[Float32, MutUntrackedOrigin, address_space=.shared],
):
    """Computes MOE_TILE output columns of `matrix` ([n, k]) times the `rows` tokens from `start`.

    Reading and unpacking a weight costs more than multiplying by it, so ROWS tokens at a time share each one.
    Each warp (32 threads) makes MOE_COLUMNS columns alone. Were all 128 threads to share one column, most would idle:
    a column of 704 4-bit weights is only 22 reads of 16 bytes.
    With SWIGLU, a source row holds two halves of `k` values, and the input is silu(first) * second. GELU replaces silu.
    The block computes that input once, into `ready` (ROWS * MOE_MAX_FFN values), for its four warps.
    With 8-bit weights, `scales` holds one float32 per output column, or one float16 for every 32 weights ([n, k / 32]).
    With 4-bit weights the float16 scales follow the weights in `matrix`, and `scales` points there.
    """
    comptime VEC = 32 if W == DType.uint8 else 16 // size_of[Scalar[W]]()  # weights in 16 bytes
    var tid = Int(thread_idx.x)
    var lane = tid % 32
    var n0 = tile * MOE_TILE + tid // 32 * MOE_COLUMNS
    var weights = matrix.unsafe_offset(n0 * k)
    for first in range(start, start + rows, ROWS):
        var last = start + rows - 1  # when fewer than ROWS are left, the last one is computed again and not written
        var acc = SIMD[DType.float32, ROWS * MOE_COLUMNS](0)
        comptime if SWIGLU:
            barrier()  # the rows before are done with `ready`
            comptime for r in range(ROWS):
                var row = src.unsafe_offset(min(first + r, last) * 2 * k)
                for i0 in range(tid * 8, k, MOE_THREADS * 8):
                    var x = row.unsafe_offset(i0).unsafe_load[width=8, alignment=16]().cast[DType.float32]()
                    var up = row.unsafe_offset(k + i0).unsafe_load[width=8, alignment=16]().cast[DType.float32]()
                    x = _swiglu[GELU](x, up)
                    comptime for i in range(8):
                        ready[unsafe_offset=r * MOE_MAX_FFN + i0 + i] = x[i]
            barrier()
        for k0 in range(lane * VEC, k, 32 * VEC):
            var x = SIMD[DType.float32, ROWS * VEC](0)
            var sum = SIMD[DType.float32, ROWS](0)
            comptime for r in range(ROWS):
                comptime if SWIGLU:
                    comptime for i in range(VEC):
                        x[r * VEC + i] = ready[unsafe_offset=r * MOE_MAX_FFN + k0 + i]
                else:
                    var row = src.unsafe_offset(min(first + r, last) * k + k0).unsafe_load[width=VEC, alignment=16]().cast[DType.float32]()
                    comptime for i in range(VEC):
                        x[r * VEC + i] = row[i]
                comptime if W == DType.uint8:
                    comptime for i in range(VEC):
                        sum[r] += x[r * VEC + i]
            comptime for j in range(MOE_COLUMNS):
                var part = SIMD[DType.float32, ROWS](0)
                comptime if W == DType.uint8:
                    # A 4-bit w placed in a float's highest fraction bits makes 1 + w / 16 without a conversion. So
                    # sum(x * (w - 8)) = 16 * (sum(x * float) - 1.5 * sum(x)).
                    var words = matrix.unsafe_offset(((n0 + j) * k + k0) // 2).unsafe_bitcast[UInt32]().unsafe_load[width=4, alignment=16]()
                    comptime for i in range(VEC):
                        comptime at = 8 * (i % 4) + (4 if i >= 16 else 0)
                        var bits = words[i % 16 // 4]
                        comptime if at <= 19:
                            bits = bits << UInt32(19 - at)
                        else:
                            bits = bits >> UInt32(at - 19)
                        var w = bitcast[DType.float32]((bits & 0x780000) | 0x3F800000)
                        comptime for r in range(ROWS):
                            part[r] = x[r * VEC + i].fma(w, part[r])
                    part = 16 * part - 24 * sum
                else:
                    var w = weights.unsafe_offset(j * k + k0).unsafe_load[width=VEC, alignment=16]().cast[DType.float32]()
                    comptime for i in range(VEC):
                        comptime for r in range(ROWS):
                            part[r] = x[r * VEC + i].fma(w[i], part[r])
                comptime if S == DType.float16:
                    part *= scales[unsafe_offset=((n0 + j) * k + k0) // 32].cast[DType.float32]()
                comptime for r in range(ROWS):
                    acc[r * MOE_COLUMNS + j] += part[r]
        comptime for r in range(ROWS):
            comptime for j in range(MOE_COLUMNS):
                var total = warp.sum(acc[r * MOE_COLUMNS + j])
                if lane == 0 and first + r <= last:
                    comptime if W == DType.int8 and S == DType.float32:
                        total *= scales[unsafe_offset=n0 + j].cast[DType.float32]()
                    dst[unsafe_offset=(first + r) * n + n0 + j] = total.cast[dtype]()


@always_inline
def _rounded(k: Int) -> Int:
    """Bytes of `k` values rounded to 8 bits: every 32 have a float32 scale and an Int32, 8 times their sum."""
    return k + k // 32 * 8


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MOE_THREADS)))
@__name(t"expert_cache_round_{SWIGLU}")
def _round_kernel[
    dtype: DType, SWIGLU: Bool, GELU: Bool
](
    dst: MutPointer[UInt8, MutUntrackedOrigin],
    src: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    state: ImmPointer[Int32, ImmUntrackedOrigin],
    rows: Int32,
    k_arg: Int32,
    stride: Int32,
    again: Int32,
):
    """Rounds the rows of `src` to 8-bit whole numbers for `_gemv_whole`. With SWIGLU it first computes the second matrix's input.

    Each thread takes 32 values. `again`: the call after the new experts, with nothing to do if there were none.
    """
    if again == 1 and state[unsafe_offset=MISSES] == 0:
        return
    var k = Int(k_arg)
    var i = Int(block_idx.x) * MOE_THREADS + Int(thread_idx.x)
    var row = i // (k // 32)
    var part = i % (k // 32)
    if row >= Int(rows):
        return
    var x = SIMD[DType.float32, 32](0)
    var most = Float32(0)
    comptime for j in range(4):
        var at = src.unsafe_offset(row * (2 * k if SWIGLU else k) + part * 32 + j * 8)
        var a = at.unsafe_load[width=8, alignment=16]().cast[DType.float32]()
        comptime if SWIGLU:
            a = _swiglu[GELU](a, at.unsafe_offset(k).unsafe_load[width=8, alignment=16]().cast[DType.float32]())
        comptime for l in range(8):
            x[j * 8 + l] = a[l]
            most = max(most, abs(a[l]))
    var scale = most / 127
    var by = 1 / scale if most > 0 else Float32(0)
    var whole = SIMD[DType.uint32, 8](0)
    var sum = Int32(0)
    comptime for l in range(32):
        var v = Int32(round(x[l] * by))
        sum += v
        whole[l // 4] |= (bitcast[DType.uint32](v) & 255) << UInt32(8 * (l % 4))
    var to = dst.unsafe_offset(row * Int(stride))
    comptime for j in range(2):
        to.unsafe_offset(part * 32 + 16 * j).unsafe_bitcast[UInt32]().unsafe_store[width=4, alignment=16](0, SIMD[DType.uint32, 4](whole[4 * j], whole[4 * j + 1], whole[4 * j + 2], whole[4 * j + 3]))
    to.unsafe_offset(k + part * 8).unsafe_bitcast[UInt32]().unsafe_store[width=2, alignment=8](0, SIMD[DType.uint32, 2](bitcast[DType.uint32](scale), bitcast[DType.uint32](8 * sum)))


@always_inline
def _dot4(a: UInt32, b: UInt32, sum: Int32) -> Int32:
    """Multiplies four pairs of 8-bit whole numbers and adds them to `sum`, in one instruction."""
    return inlined_assembly["dp4a.s32.s32 $0, $1, $2, $3;", Int32, constraints="=r,r,r,r", has_side_effect=False](a, b, sum)


@always_inline
def _gemv_whole[
    dtype: DType, //
](
    dst: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    src: ImmPointer[UInt8, ImmUntrackedOrigin],
    stride: Int,
    matrix: ImmPointer[UInt8, ImmUntrackedOrigin],
    start: Int,
    rows: Int,
    tile: Int,
    n: Int,
    k: Int,
):
    """`_gemv_block` for many tokens and 4-bit weights, in whole numbers. `src` comes from `_round_kernel`, `stride` bytes a row.

    One instruction multiplies four pairs, where floats take one for each. SHARED_ROWS tokens share each weight.
    """
    comptime ROWS = SHARED_ROWS
    comptime assert ROWS * MOE_COLUMNS == 32, "each thread of a warp ends with one result"
    var tid = Int(thread_idx.x)
    var lane = tid % 32
    var n0 = tile * MOE_TILE + tid // 32 * MOE_COLUMNS
    var scales = matrix.unsafe_offset(n * k // 2).unsafe_bitcast[Float16]()
    for first in range(start, start + rows, ROWS):
        var last = start + rows - 1  # when fewer than ROWS are left, the last one is computed again and not written
        var acc = SIMD[DType.float32, 32](0)
        for part in range(lane, k // 32, 32):
            var x = SIMD[DType.uint32, ROWS * 8](0)
            var scale = SIMD[DType.float32, ROWS](0)
            var sum = SIMD[DType.int32, ROWS](0)
            comptime for r in range(ROWS):
                var row = src.unsafe_offset(min(first + r, last) * stride)
                comptime for half in range(2):
                    var some = row.unsafe_offset(part * 32 + 16 * half).unsafe_bitcast[UInt32]().unsafe_load[width=4, alignment=16]()
                    comptime for i in range(4):
                        x[r * 8 + 4 * half + i] = some[i]
                var two = row.unsafe_offset(k + part * 8).unsafe_bitcast[UInt32]().unsafe_load[width=2, alignment=8]()
                scale[r] = bitcast[DType.float32](two[0])
                sum[r] = bitcast[DType.int32](two[1])
            comptime for j in range(MOE_COLUMNS):
                var words = matrix.unsafe_offset((n0 + j) * k // 2 + part * 16).unsafe_bitcast[UInt32]().unsafe_load[width=4, alignment=16]()
                var dot = SIMD[DType.int32, ROWS](0)
                comptime for i in range(4):  # the low halves hold the first 16 weights, the high halves the others
                    var low = words[i] & 0x0F0F0F0F
                    var high = (words[i] >> 4) & 0x0F0F0F0F
                    comptime for r in range(ROWS):
                        dot[r] = _dot4(x[r * 8 + i], low, dot[r])
                        dot[r] = _dot4(x[r * 8 + 4 + i], high, dot[r])
                var s = scales[unsafe_offset=(n0 + j) * (k // 32) + part].cast[DType.float32]()
                comptime for r in range(ROWS):
                    acc[r * MOE_COLUMNS + j] = Float32(dot[r] - sum[r]).fma(scale[r] * s, acc[r * MOE_COLUMNS + j])  # the weights are stored plus 8
        # Adds up the 32 threads' parts of 32 results. Pairs of threads swap halves, so each step leaves half as many; at last each has one.
        comptime for step in range(5):
            comptime HALF = 16 >> step
            var upper = lane & HALF != 0
            comptime for i in range(HALF):
                var keep = acc[i + HALF] if upper else acc[i]
                var give = acc[i] if upper else acc[i + HALF]
                acc[i] = keep + warp.shuffle_xor(give, UInt32(HALF))
        var row = first + lane // MOE_COLUMNS
        if row <= last:
            dst[unsafe_offset=row * n + n0 + lane % MOE_COLUMNS] = acc[0].cast[dtype]()


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MOE_THREADS)))
@__name(t"expert_cache_moe_{STAGE}_{ROWS}")
def _moe_kernel[
    dtype: DType, W: DType, STAGE: Int, GELU: Bool, ROWS: Int
](
    y: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    h: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    x: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    whole: ImmPointer[UInt8, ImmUntrackedOrigin],
    pool_a: MutPointer[Scalar[W], MutUntrackedOrigin],
    pool_b: MutPointer[Scalar[W], MutUntrackedOrigin],
    scale_a: ImmPointer[Float32, ImmUntrackedOrigin],
    scale_b: ImmPointer[Float32, ImmUntrackedOrigin],
    host: ImmPointer[UInt8, ImmUntrackedOrigin],
    state: ImmPointer[Int32, ImmUntrackedOrigin],
    starts: ImmPointer[UInt32, ImmUntrackedOrigin],
    turns_arg: Int32,
    dim_arg: Int32,
    ffn_arg: Int32,
):
    """Runs one step of `expert_cache.moe`. The first blocks copy, so they start at once; the rest compute."""
    var turns = Int(turns_arg)
    var dim = Int(dim_arg)
    var ffn = Int(ffn_arg)
    var misses = Int(state[unsafe_offset=MISSES])
    var block = Int(block_idx.x)
    comptime if STAGE < 2:
        if block < MOE_COPY_BLOCKS:
            var pool = (pool_a if STAGE == 0 else pool_b).unsafe_bitcast[UInt8]()
            var pieces = _matrix_bytes[W]((2 if STAGE == 0 else 1) * ffn * dim) // 16
            var total = misses * pieces
            var piece = block * MOE_THREADS + Int(thread_idx.x)
            while piece < total:
                var m = piece // pieces
                var at = 16 * (piece - m * pieces)
                var slot = Int(state[unsafe_offset=MISS_SLOT + m])
                var expert = Int(state[unsafe_offset=MISS_EXPERT + m])
                var data = host.unsafe_offset(expert * 16 * pieces + at).unsafe_load[width=16, alignment=16]()
                pool.unsafe_offset(slot * 16 * pieces + at).unsafe_store[width=16, alignment=16](0, data)
                piece += MOE_COPY_BLOCKS * MOE_THREADS
            return
        block -= MOE_COPY_BLOCKS

    # The blocks take the slots in use in turn; there are at most `turns` of them. `up` makes h from x with the first matrix; otherwise y from h with the second.
    var up_blocks = turns * (2 * ffn // MOE_TILE)
    var up = STAGE == 0 or (STAGE == 1 and block < up_blocks)
    comptime if STAGE == 1:
        if not up:
            block -= up_blocks
    if block % turns >= Int(state[unsafe_offset=USED]):
        return
    var slot = Int(state[unsafe_offset=USED_SLOT + block % turns])
    var missing = False
    for m in range(misses):
        if Int(state[unsafe_offset=MISS_SLOT + m]) == slot:
            missing = True
    # Step 0: up for the experts already here. Step 1: up for the new ones, down for the others. Step 2: down for the new ones.
    if missing != (STAGE == 2 or (STAGE == 1 and up)):
        return
    var expert = Int(state[unsafe_offset=OWNER + slot]) - 1
    var start = Int(starts[unsafe_offset=expert])
    var rows = Int(starts[unsafe_offset=expert + 1]) - start
    comptime WHOLE = W == DType.uint8 and ROWS > 1
    var stride = _rounded(dim) + _rounded(ffn)  # a row of `whole`: x, then the second matrix's input
    var ready = unsafe_stack_allocation[1 if WHOLE else ROWS * MOE_MAX_FFN, Float32, address_space=.shared]().unsafe_origin_cast[MutUntrackedOrigin]()
    if up:
        comptime if STAGE < 2:
            var matrix = pool_a.as_imm().unsafe_offset(slot * _matrix_bytes[W](2 * ffn * dim) // size_of[Scalar[W]]())
            comptime if WHOLE:
                _gemv_whole(h, whole, stride, matrix.unsafe_bitcast[UInt8](), start, rows, block // turns, 2 * ffn, dim)
            elif W == DType.uint8:
                _gemv_block[ROWS, False](h, x, matrix, matrix.unsafe_offset(ffn * dim).unsafe_bitcast[Float16](), start, rows, block // turns, 2 * ffn, dim, ready)
            else:
                _gemv_block[ROWS, False](h, x, matrix, scale_a.unsafe_offset(expert * 2 * ffn), start, rows, block // turns, 2 * ffn, dim, ready)
    else:
        comptime if STAGE > 0:
            var matrix = pool_b.as_imm().unsafe_offset(slot * _matrix_bytes[W](dim * ffn) // size_of[Scalar[W]]())
            comptime if WHOLE:
                _gemv_whole(y, whole.unsafe_offset(_rounded(dim)), stride, matrix.unsafe_bitcast[UInt8](), start, rows, block // turns, dim, ffn)
            elif W == DType.uint8:
                _gemv_block[ROWS, True, GELU](y, h.as_imm(), matrix, matrix.unsafe_offset(dim * ffn // 2).unsafe_bitcast[Float16](), start, rows, block // turns, dim, ffn, ready)
            else:
                _gemv_block[ROWS, True, GELU](y, h.as_imm(), matrix, scale_b.unsafe_offset(expert * dim), start, rows, block // turns, dim, ffn, ready)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MOE_THREADS)))
@__name(t"expert_cache_linear_{ROWS}")
def _linear_kernel[
    dtype: DType, W: DType, ROWS: Int
](
    y: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    x: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    whole: ImmPointer[UInt8, ImmUntrackedOrigin],
    weights: ImmPointer[Scalar[W], ImmUntrackedOrigin],
    scales: ImmPointer[Float16, ImmUntrackedOrigin],
    rows: Int32,
    n: Int32,
    k: Int32,
):
    var unused = unsafe_stack_allocation[1, Float32, address_space=.shared]()
    var ready = unused.unsafe_origin_cast[MutUntrackedOrigin]()
    var tiles = Int(n) // MOE_TILE
    var tile = Int(block_idx.x) % tiles
    var start = Int(block_idx.x) // tiles * LINEAR_ROWS
    var mine = min(Int(rows) - start, LINEAR_ROWS)
    comptime if W == DType.uint8 and ROWS > 1:
        _gemv_whole(y, whole, _rounded(Int(k)), weights.unsafe_bitcast[UInt8](), start, mine, tile, Int(n), Int(k))
    elif W == DType.uint8:
        _gemv_block[ROWS, False](y, x, weights, weights.unsafe_offset(Int(n) * Int(k) // 2).unsafe_bitcast[Float16](), start, mine, tile, Int(n), Int(k), ready)
    else:
        _gemv_block[ROWS, False](y, x, weights, scales, start, mine, tile, Int(n), Int(k), ready)


def _round[
    dtype: DType, //, SWIGLU: Bool, GELU: Bool
](
    dst: MutPointer[UInt8, _],
    src: ImmPointer[Scalar[dtype], _],
    state_row: ImmPointer[Int32, _],
    rows: Int,
    k: Int,
    stride: Int,
    again: Int,
    ctx: DeviceContext,
) raises:
    ctx.enqueue_function[_round_kernel[dtype, SWIGLU, GELU]](
        dst.unsafe_origin_cast[MutUntrackedOrigin](),
        src.unsafe_origin_cast[ImmUntrackedOrigin](),
        state_row.unsafe_origin_cast[ImmUntrackedOrigin](),
        Int32(rows), Int32(k), Int32(stride), Int32(again),
        grid_dim=(rows * (k // 32) + MOE_THREADS - 1) // MOE_THREADS, block_dim=MOE_THREADS)


@extensibility.register("expert_cache.linear")
struct ExpertCacheLinear:
    """An ordinary product by the experts' method: `x` [tokens, k], 8-bit `weights` [n, k], `scales` [n, k / 32].

    4-bit weights are [n, k * 9 / 16] bytes with the scales inside, as for the experts, and `scales` is not read.
    `whole` is working space for them: k * 5 / 4 bytes a token.
    """

    @staticmethod
    def execute(
        y: Some[Output & Tensor],
        whole: Some[Output & Tensor],
        x: Some[Input & Tensor],
        weights: Some[Input & Tensor],
        scales: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(whole), TileTensorable)
        comptime assert conforms_to(type_of(weights), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime D = type_of(x).dtype
        comptime W = type_of(weights).dtype
        comptime assert W == DType.int8 or W == DType.uint8, "the weights must be 8-bit whole numbers or packed 4-bit ones"
        var x_t = x.to_tile_tensor[D]()
        var w_t = weights.to_tile_tensor[W]()
        var s_t = scales.to_tile_tensor[.float16]()
        var whole_t = whole.to_tile_tensor[.uint8]()
        var rows = Int(x_t.dim[0]())
        var n = Int(w_t.dim[0]())
        var k = Int(w_t.dim[1]())
        comptime if W == DType.uint8:
            k = k // 9 * 16
        var fits = Int(x_t.dim[1]()) == k and n % MOE_TILE == 0 and k % 32 == 0
        comptime if W == DType.int8:
            fits = fits and Int(s_t.dim[0]()) == n and Int(s_t.dim[1]()) == k // 32
        else:
            fits = fits and k % 64 == 0 and Int(whole_t.dim[0]()) == rows and Int(whole_t.dim[1]()) == _rounded(k)
        if not fits:
            raise Error("expert_cache.linear: shapes do not fit")

        def send[ROWS: Int]() raises {imm}:
            ctx.enqueue_function[_linear_kernel[D, W, ROWS]](
                y.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                x_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                whole_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                w_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                s_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                Int32(rows), Int32(n), Int32(k),
                grid_dim=n // MOE_TILE * ((rows + LINEAR_ROWS - 1) // LINEAR_ROWS), block_dim=MOE_THREADS)

        if rows == 1:
            send[1]()
        else:
            comptime if W == DType.uint8:
                _round[False, False](whole_t.unsafe_ptr(), x_t.unsafe_ptr().as_imm(), whole_t.unsafe_ptr().as_imm().unsafe_bitcast[Int32](), rows, k, _rounded(k), 0, ctx)
            send[SHARED_ROWS]()


@extensibility.register("expert_cache.moe")
struct ExpertCacheMoe:
    """Finds a slot for every expert in use and computes the experts' SwiGLU while the missing ones are copied.

    `x` holds the tokens in the order of their experts, `starts` [experts + 1] the first row of each expert.
    Takes as many passes as it needs when the experts do not all fit.
    `h` and `whole` are working space; only 4-bit weights use `whole`, (dim + ffn) * 5 / 4 bytes a row. The new experts' weights arrive in `pool_a` and `pool_b`.
    `scale_a` and `scale_b` are [experts, output rows] for 8-bit weights and are not read otherwise.
    With 4-bit weights the last dimension of the pools and hosts is in bytes, scales included: k * 9 / 16.
    """

    @staticmethod
    def execute[GELU: Bool](
        y: Some[Output & Tensor],
        h: Some[Output & Tensor],
        whole: Some[Output & Tensor],
        x: Some[Input & Tensor],
        starts: Some[Input & Tensor],
        state: Some[MutableInput & Tensor],
        pool_a: Some[MutableInput & Tensor],
        pool_b: Some[MutableInput & Tensor],
        host_a: Some[Input & Tensor],
        host_b: Some[Input & Tensor],
        scale_a: Some[Input & Tensor],
        scale_b: Some[Input & Tensor],
        layer: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(h), TileTensorable)
        comptime assert conforms_to(type_of(whole), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(starts), TileTensorable)
        comptime assert conforms_to(type_of(state), TileTensorable)
        comptime assert conforms_to(type_of(pool_a), TileTensorable)
        comptime assert conforms_to(type_of(pool_b), TileTensorable)
        comptime assert conforms_to(type_of(host_a), TileTensorable)
        comptime assert conforms_to(type_of(host_b), TileTensorable)
        comptime assert conforms_to(type_of(scale_a), TileTensorable)
        comptime assert conforms_to(type_of(scale_b), TileTensorable)
        comptime D = type_of(x).dtype
        comptime W = type_of(pool_a).dtype
        comptime assert W == D or W == DType.int8 or W == DType.uint8, "the weights must be like x, 8-bit whole numbers, or packed 4-bit ones"
        var pa = pool_a.to_tile_tensor[W]()
        var pb = pool_b.to_tile_tensor[W]()
        var num_slots = Int(pa.dim[0]())
        var dim = Int(pa.dim[2]())
        var ffn = Int(pb.dim[2]())
        comptime if W == DType.uint8:
            dim = dim // 9 * 16
            ffn = ffn // 9 * 16
        var num_experts = Int(host_a.to_tile_tensor[W]().dim[0]())
        _ = _pool_bytes(pool_a, host_a, num_slots, num_experts)
        _ = _pool_bytes(pool_b, host_b, num_slots, num_experts)
        if Int(pa.dim[1]()) != 2 * ffn or Int(pb.dim[1]()) != dim:
            raise Error("expert_cache: the pools must be [slots, 2 * ffn, dim] and [slots, dim, ffn]")
        if ffn > MOE_MAX_FFN:
            raise Error("expert_cache: ffn must be at most ", MOE_MAX_FFN)
        if dim % MOE_TILE != 0 or ffn % MOE_TILE != 0:
            raise Error("expert_cache: dim and ffn must be multiples of ", MOE_TILE)
        var sa = scale_a.to_tile_tensor[.float32]()
        var sb = scale_b.to_tile_tensor[.float32]()
        comptime if W == DType.int8:
            if Int(sa.dim[0]()) != num_experts or Int(sa.dim[1]()) != 2 * ffn or Int(sb.dim[0]()) != num_experts or Int(sb.dim[1]()) != dim:
                raise Error("expert_cache: the scales must be [experts, 2 * ffn] and [experts, dim]")
        var state_t = state.to_tile_tensor[.int32]()
        if Int(state_t.dim[1]()) != STATE_WIDTH or Int(layer) >= Int(state_t.dim[0]()):
            raise Error("expert_cache: bad state shape or layer")
        var starts_t = starts.to_tile_tensor[.uint32]()
        if Int(starts_t.dim[0]()) != num_experts + 1:
            raise Error("expert_cache: starts must be [experts + 1]")
        var state_row = state_t.unsafe_ptr().unsafe_offset(Int(layer) * STATE_WIDTH)
        var most = min(num_experts, Int(x.to_tile_tensor[D]().dim[0]()))  # no more experts in use than rows of x
        var turns = min(num_slots, most)
        var rows = Int(x.to_tile_tensor[D]().dim[0]())
        var whole_t = whole.to_tile_tensor[.uint8]()
        var stride = _rounded(dim) + _rounded(ffn)
        comptime if W == DType.uint8:
            if dim % 64 != 0 or ffn % 64 != 0 or Int(whole_t.dim[0]()) != rows or Int(whole_t.dim[1]()) != stride:
                raise Error("expert_cache: 4-bit weights need multiples of 64 and working space of (dim + ffn) * 5 / 4 bytes a row")
        var up_blocks = turns * (2 * ffn // MOE_TILE)
        var down_blocks = turns * (dim // MOE_TILE)


        def send[ROWS: Int]() raises {imm}:
            comptime for STAGE in range(3):
                comptime if W == DType.uint8 and ROWS > 1 and STAGE > 0:  # what the step before made becomes the second matrix's input
                    _round[True, GELU](whole_t.unsafe_ptr().unsafe_offset(_rounded(dim)), h.to_tile_tensor[D]().unsafe_ptr().as_imm(), state_row.as_imm(), rows, ffn, stride, STAGE - 1, ctx)
                var host = (host_a.to_tile_tensor[W]().unsafe_ptr().as_imm().unsafe_bitcast[UInt8]().unsafe_origin_cast[ImmUntrackedOrigin]())
                comptime if STAGE == 1:
                    host = host_b.to_tile_tensor[W]().unsafe_ptr().as_imm().unsafe_bitcast[UInt8]().unsafe_origin_cast[ImmUntrackedOrigin]()
                var grid = MOE_COPY_BLOCKS + up_blocks
                comptime if STAGE == 1:
                    grid += down_blocks
                comptime if STAGE == 2:
                    grid = down_blocks
                ctx.enqueue_function[_moe_kernel[D, W, STAGE, GELU, ROWS]](
                    y.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    h.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    x.to_tile_tensor[D]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                    whole_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                    pa.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    pb.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    sa.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                    sb.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                    host,
                    state_row.as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                    starts_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                    Int32(turns),
                    Int32(dim),
                    Int32(ffn),
                    grid_dim=grid,
                    block_dim=MOE_THREADS,
                )

        comptime if W == DType.uint8:
            if most > 8:
                _round[False, False](whole_t.unsafe_ptr(), x.to_tile_tensor[D]().unsafe_ptr().as_imm(), state_row.as_imm(), rows, dim, stride, 0, ctx)
        for turn in range((most + num_slots - 1) // num_slots):
            _resolve[PASSES=True](state_row, starts_t.unsafe_ptr().as_imm().unsafe_bitcast[Int32](), state_row, 0, num_experts, num_slots, ctx, turn)
            if most <= 8:  # one token
                send[1]()
            else:
                send[SHARED_ROWS]()
