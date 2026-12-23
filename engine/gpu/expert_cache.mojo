"""An LRU expert cache: finds the experts a step needs and copies the missing ones into VRAM.

All expert weights live in pinned host memory. The GPU holds a pool with fewer slots per layer.

- `expert_cache.fetch`: finds and copies, for one pool of plain bytes that all layers share (the simplest form).
- `expert_cache.linear`: an ordinary product with 8-bit weights, for the parts that are not experts.
- `expert_cache.resolve`, then `expert_cache.moe`: finds, then copies while it computes the experts' output (what the engine uses).
  Here one layer's experts are two matrices, each with its own pool. Their weights are bfloat16 like the tokens, or
  8-bit whole numbers with one scale per output row; those scales are small, so all of them stay in VRAM.
  Or 4 bits, as in GGUF's Q4_0: a matrix is [n, k / 2] bytes, the first 16 of 32 weights in the low halves, then
  [n, k / 32] float16 scales. Both parts are copied together. Its dtype is uint8.

The GPU work has two parts:

1. resolve: marks the experts in use, finds them in the slot table, and gives each missing
   expert the least recently used slot that this call does not need.
2. copy: reads each missing expert straight from pinned host memory into its slot.

The CPU never waits for the GPU.
If a call needs more distinct experts than there are slots, nothing is changed, every returned
slot is -1, and the state's OVERFLOW counter goes up: the caller must split its input.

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
from std.math import exp
from std.memory import unsafe_stack_allocation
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
comptime MISS_SLOT = CLOCK + 8  # [N] slot filled by each miss
comptime MISS_EXPERT = MISS_SLOT + MAX_EXPERTS  # [N] expert of each miss
comptime STATE_WIDTH = MISS_EXPERT + MAX_EXPERTS


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MAX_EXPERTS)))
@__name("expert_cache_resolve")
def _resolve_kernel(
    slots_out: MutPointer[Int32, MutUntrackedOrigin],
    experts: ImmPointer[Int32, ImmUntrackedOrigin],
    state: MutPointer[Int32, MutUntrackedOrigin],
    count_arg: Int32,
    num_experts_arg: Int32,
    num_slots_arg: Int32,
):
    # One block of MAX_EXPERTS threads. Thread t looks after expert t and slot t.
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
    for j in range(MAX_EXPERTS):
        if need[unsafe_offset=j] == 1:
            needed += 1
            if where_is[unsafe_offset=j] < 0:
                misses += 1
                if j < t:
                    miss_rank += 1
        var other = age[unsafe_offset=j]
        if other >= 0 and (other < my_age or (other == my_age and j < t)):
            slot_rank += 1
    var refused = needed > num_slots or bad[unsafe_offset=0] == 1
    var is_miss = need[unsafe_offset=t] == 1 and where_is[unsafe_offset=t] < 0
    barrier()
    if my_age >= 0:
        victim[unsafe_offset=slot_rank] = Int32(t)
    barrier()

    if refused:
        for i in range(t, count, MAX_EXPERTS):
            slots_out[unsafe_offset=i] = -1
        if t == 0:
            state[unsafe_offset=MISSES] = 0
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
    if t == 0:
        state[unsafe_offset=CLOCK] = clock
        state[unsafe_offset=MISSES] = Int32(misses)
        state[unsafe_offset=TOTAL_NEED] = state[unsafe_offset=TOTAL_NEED] + Int32(needed)
        state[unsafe_offset=TOTAL_MISS] = state[unsafe_offset=TOTAL_MISS] + Int32(misses)
    barrier()

    # 5. Return the slot of every requested expert.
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


def _resolve(
    slots: MutPointer[Int32, _],
    experts: ImmPointer[Int32, _],
    state_row: MutPointer[Int32, _],
    count: Int,
    num_experts: Int,
    num_slots: Int,
    ctx: DeviceContext,
) raises:
    if num_slots > MAX_EXPERTS or num_experts > MAX_EXPERTS:
        raise Error("expert_cache: at most ", MAX_EXPERTS, " experts and slots per layer")
    ctx.enqueue_function[_resolve_kernel](
        slots.unsafe_origin_cast[MutUntrackedOrigin](),
        experts.unsafe_origin_cast[ImmUntrackedOrigin](),
        state_row.unsafe_origin_cast[MutUntrackedOrigin](),
        Int32(count),
        Int32(num_experts),
        Int32(num_slots),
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
comptime MOE_MAX_ROWS = 8  # most tokens per expert
comptime MOE_WARPS = MOE_THREADS // 32


@always_inline
def _matrix_bytes[W: DType](weights: Int) -> Int:
    """4-bit weights take 18 bytes for every 32."""
    return weights // 16 * 9 if W == DType.uint8 else weights * size_of[Scalar[W]]()


@always_inline
def _gemv_block[
    dtype: DType, W: DType, S: DType, //, SWIGLU: Bool, GELU: Bool = False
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
    sums: MutPointer[Float32, MutUntrackedOrigin, address_space=.shared],
):
    """Computes MOE_TILE output columns of `matrix` ([n, k]) times the `rows` tokens from `start`.

    With SWIGLU, a source row holds two halves of `k` values, and the input is silu(first) * second. GELU replaces silu.
    With 8-bit weights, `scales` holds one float32 per output column, or one float16 for every 32 weights ([n, k / 32]).
    With 4-bit weights the float16 scales follow the weights in `matrix`, and `scales` points there.
    """
    comptime VEC = 32 if W == DType.uint8 else 16 // size_of[Scalar[W]]()  # weights in 16 bytes
    var tid = Int(thread_idx.x)
    var warp_at = tid // 32 * MOE_MAX_ROWS
    var n0 = tile * MOE_TILE
    var weights = matrix.unsafe_offset(n0 * k)
    var acc = SIMD[DType.float32, MOE_TILE](0)
    for r in range(rows):
        comptime for j in range(MOE_TILE):
            acc[j] = 0
        var row = src.unsafe_offset((start + r) * (2 * k if SWIGLU else k))
        for k0 in range(tid * VEC, k, MOE_THREADS * VEC):
            var x = row.unsafe_offset(k0).unsafe_load[width=VEC, alignment=16]().cast[DType.float32]()
            comptime if SWIGLU:
                var up = row.unsafe_offset(k + k0).unsafe_load[width=VEC, alignment=16]().cast[DType.float32]()
                comptime if GELU:  # the tanh form; tanh(a) = 1 - 2 / (exp(2a) + 1)
                    x = x * (1 - 1 / (exp(1.5957691216057308 * (x + 0.044715 * x * x * x)) + 1)) * up
                else:
                    x = x / (1 + exp(-x)) * up
            comptime for j in range(MOE_TILE):
                var part = Float32(0)
                comptime if W == DType.uint8:
                    var b = matrix.unsafe_offset(((n0 + j) * k + k0) // 2).unsafe_load[width=16, alignment=16]().cast[DType.int32]()
                    comptime for i in range(16):
                        part += x[i] * Float32((b[i] & 15) - 8) + x[i + 16] * Float32((b[i] >> 4) - 8)
                else:
                    var w = weights.unsafe_offset(j * k + k0).unsafe_load[width=VEC, alignment=16]().cast[DType.float32]()
                    comptime for i in range(VEC):
                        part += x[i] * w[i]
                comptime if S == DType.float16:
                    part *= scales[unsafe_offset=((n0 + j) * k + k0) // 32].cast[DType.float32]()
                acc[j] += part
        comptime for j in range(MOE_TILE):
            var part = warp.sum(acc[j])
            if tid % 32 == 0:
                sums[unsafe_offset=(warp_at + r) * MOE_TILE + j] = part
    barrier()
    if tid < MOE_TILE:
        for r in range(rows):
            var total = Float32(0)
            for w in range(MOE_WARPS):
                total += sums[unsafe_offset=(w * MOE_MAX_ROWS + r) * MOE_TILE + tid]
            comptime if W == DType.int8 and S == DType.float32:
                total *= scales[unsafe_offset=n0 + tid].cast[DType.float32]()
            dst[unsafe_offset=(start + r) * n + n0 + tid] = total.cast[dtype]()


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MOE_THREADS)))
@__name(t"expert_cache_moe_{STAGE}")
def _moe_kernel[
    dtype: DType, W: DType, STAGE: Int, GELU: Bool
](
    y: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    h: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    x: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    pool_a: MutPointer[Scalar[W], MutUntrackedOrigin],
    pool_b: MutPointer[Scalar[W], MutUntrackedOrigin],
    scale_a: ImmPointer[Float32, ImmUntrackedOrigin],
    scale_b: ImmPointer[Float32, ImmUntrackedOrigin],
    host: ImmPointer[UInt8, ImmUntrackedOrigin],
    state: ImmPointer[Int32, ImmUntrackedOrigin],
    starts: ImmPointer[UInt32, ImmUntrackedOrigin],
    slots_arg: Int32,
    dim_arg: Int32,
    ffn_arg: Int32,
):
    """Runs one step of `expert_cache.moe`. The first blocks copy, so they start at once; the rest compute."""
    var slots = Int(slots_arg)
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

    # The blocks take the slots in turn. `up` makes h from x with the first matrix; otherwise y from h with the second.
    var up_blocks = slots * (2 * ffn // MOE_TILE)
    var up = STAGE == 0 or (STAGE == 1 and block < up_blocks)
    comptime if STAGE == 1:
        if not up:
            block -= up_blocks
    var slot = block % slots
    if starts[unsafe_offset=slot] == starts[unsafe_offset=slot + 1]:
        return
    var missing = False
    for m in range(misses):
        if Int(state[unsafe_offset=MISS_SLOT + m]) == slot:
            missing = True
    # Step 0: up for the experts already here. Step 1: up for the new ones, down for the others. Step 2: down for the new ones.
    if missing != (STAGE == 2 or (STAGE == 1 and up)):
        return
    var expert = Int(state[unsafe_offset=OWNER + slot]) - 1
    var start = Int(starts[unsafe_offset=slot])
    var rows = Int(starts[unsafe_offset=slot + 1]) - start
    var sums = unsafe_stack_allocation[MOE_WARPS * MOE_MAX_ROWS * MOE_TILE, Float32, address_space=.shared]()
    var sums_ptr = sums.unsafe_origin_cast[MutUntrackedOrigin]()
    if up:
        comptime if STAGE < 2:
            var matrix = pool_a.as_imm().unsafe_offset(slot * _matrix_bytes[W](2 * ffn * dim) // size_of[Scalar[W]]())
            comptime if W == DType.uint8:
                _gemv_block[False](h, x, matrix, matrix.unsafe_offset(ffn * dim).unsafe_bitcast[Float16](), start, rows, block // slots, 2 * ffn, dim, sums_ptr)
            else:
                _gemv_block[False](h, x, matrix, scale_a.unsafe_offset(expert * 2 * ffn), start, rows, block // slots, 2 * ffn, dim, sums_ptr)
    else:
        comptime if STAGE > 0:
            var matrix = pool_b.as_imm().unsafe_offset(slot * _matrix_bytes[W](dim * ffn) // size_of[Scalar[W]]())
            comptime if W == DType.uint8:
                _gemv_block[True, GELU](y, h.as_imm(), matrix, matrix.unsafe_offset(dim * ffn // 2).unsafe_bitcast[Float16](), start, rows, block // slots, dim, ffn, sums_ptr)
            else:
                _gemv_block[True, GELU](y, h.as_imm(), matrix, scale_b.unsafe_offset(expert * dim), start, rows, block // slots, dim, ffn, sums_ptr)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MOE_THREADS)))
@__name("expert_cache_linear")
def _linear_kernel[
    dtype: DType, W: DType
](
    y: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    x: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    weights: ImmPointer[Scalar[W], ImmUntrackedOrigin],
    scales: ImmPointer[Float16, ImmUntrackedOrigin],
    rows: Int32,
    n: Int32,
    k: Int32,
):
    var sums = unsafe_stack_allocation[MOE_WARPS * MOE_MAX_ROWS * MOE_TILE, Float32, address_space=.shared]()
    _gemv_block[False](y, x, weights, scales, 0, Int(rows), Int(block_idx.x), Int(n), Int(k), sums.unsafe_origin_cast[MutUntrackedOrigin]())


@extensibility.register("expert_cache.linear")
struct ExpertCacheLinear:
    """An ordinary product with 8-bit weights, by the experts' method: `x` [at most 8 tokens, k], `weights` [n, k], `scales` [n, k / 32]."""

    @staticmethod
    def execute(
        y: Some[Output & Tensor],
        x: Some[Input & Tensor],
        weights: Some[Input & Tensor],
        scales: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(weights), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime D = type_of(x).dtype
        comptime W = type_of(weights).dtype
        comptime assert W == DType.int8, "the weights must be 8-bit whole numbers"
        var x_t = x.to_tile_tensor[D]()
        var w_t = weights.to_tile_tensor[W]()
        var s_t = scales.to_tile_tensor[.float16]()
        var rows = Int(x_t.dim[0]())
        var n = Int(w_t.dim[0]())
        var k = Int(w_t.dim[1]())
        if Int(x_t.dim[1]()) != k or Int(s_t.dim[0]()) != n or Int(s_t.dim[1]()) != k // 32 or rows > MOE_MAX_ROWS or n % MOE_TILE != 0 or k % 32 != 0:
            raise Error("expert_cache.linear: shapes do not fit")
        ctx.enqueue_function[_linear_kernel[D, W]](
            y.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            x_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            w_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            s_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            Int32(rows), Int32(n), Int32(k),
            grid_dim=n // MOE_TILE, block_dim=MOE_THREADS)


@extensibility.register("expert_cache.resolve")
struct ExpertCacheResolve:
    """Finds a slot for every requested expert and queues the misses. `expert_cache.moe` must follow and copy them."""

    @staticmethod
    def execute(
        slots: Some[Output & Tensor],
        experts: Some[Input & Tensor],
        state: Some[MutableInput & Tensor],
        layer: UInt32,
        num_experts: UInt32,
        num_slots: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(slots), TileTensorable)
        comptime assert conforms_to(type_of(experts), TileTensorable)
        comptime assert conforms_to(type_of(state), TileTensorable)
        var experts_t = experts.to_tile_tensor[.int32]()
        var state_t = state.to_tile_tensor[.int32]()
        if Int(state_t.dim[1]()) != STATE_WIDTH or Int(layer) >= Int(state_t.dim[0]()):
            raise Error("expert_cache: bad state shape or layer")
        _resolve(
            slots.to_tile_tensor[.int32]().unsafe_ptr(),
            experts_t.unsafe_ptr().as_imm(),
            state_t.unsafe_ptr().unsafe_offset(Int(layer) * STATE_WIDTH),
            Int(experts_t.dim[0]()) * Int(experts_t.dim[1]()),
            Int(num_experts),
            Int(num_slots),
            ctx,
        )


@extensibility.register("expert_cache.moe")
struct ExpertCacheMoe:
    """The experts' SwiGLU, computed while the missing experts are copied.

    `x` holds the tokens in slot order, `starts` the first row of each slot, at most 8 rows per slot.
    `h` is working space. The new experts' weights arrive in `pool_a` and `pool_b`.
    `scale_a` and `scale_b` are [experts, output rows] for 8-bit weights and are not read otherwise.
    With 4-bit weights the last dimension of the pools and hosts is in bytes, scales included: k * 9 / 16.
    """

    @staticmethod
    def execute[GELU: Bool](
        y: Some[Output & Tensor],
        h: Some[Output & Tensor],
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
        if dim % MOE_TILE != 0 or ffn % MOE_TILE != 0:
            raise Error("expert_cache: dim and ffn must be multiples of ", MOE_TILE)
        var sa = scale_a.to_tile_tensor[.float32]()
        var sb = scale_b.to_tile_tensor[.float32]()
        comptime if W == DType.int8:
            if Int(sa.dim[0]()) != num_experts or Int(sa.dim[1]()) != 2 * ffn or Int(sb.dim[0]()) != num_experts or Int(sb.dim[1]()) != dim:
                raise Error("expert_cache: the scales must be [experts, 2 * ffn] and [experts, dim]")
        var state_row = state.to_tile_tensor[.int32]().unsafe_ptr().unsafe_offset(Int(layer) * STATE_WIDTH)
        var up_blocks = num_slots * (2 * ffn // MOE_TILE)
        var down_blocks = num_slots * (dim // MOE_TILE)

        comptime for STAGE in range(3):
            var host = (host_a.to_tile_tensor[W]().unsafe_ptr().as_imm().unsafe_bitcast[UInt8]().unsafe_origin_cast[ImmUntrackedOrigin]())
            comptime if STAGE == 1:
                host = host_b.to_tile_tensor[W]().unsafe_ptr().as_imm().unsafe_bitcast[UInt8]().unsafe_origin_cast[ImmUntrackedOrigin]()
            var grid = MOE_COPY_BLOCKS + up_blocks
            comptime if STAGE == 1:
                grid += down_blocks
            comptime if STAGE == 2:
                grid = down_blocks
            ctx.enqueue_function[_moe_kernel[D, W, STAGE, GELU]](
                y.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                h.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                x.to_tile_tensor[D]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                pa.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                pb.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                sa.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                sb.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                host,
                state_row.as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                starts.to_tile_tensor[.uint32]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                Int32(num_slots),
                Int32(dim),
                Int32(ffn),
                grid_dim=grid,
                block_dim=MOE_THREADS,
            )
