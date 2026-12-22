"""An LRU expert cache: finds the experts a step needs and copies the missing ones into VRAM.

All expert weights live in pinned host memory. The GPU holds a pool with fewer slots per layer.

- `expert_cache.fetch`: finds and copies, for one pool of plain bytes that all layers share (stage 1).
- `expert_cache.resolve`, then `expert_cache.moe`: finds, then copies while it computes the experts' output (stage 3).
  Here one layer's experts are two matrices, each with its own pool.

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

comptime MAX_EXPERTS = 64
"""Most experts, and most slots, per layer. Also the resolve kernel's thread count."""

# Layout of one layer's Int32 state row. All zero means an empty cache.
comptime OWNER = 0  # [64] expert held by each slot, plus one; 0 = empty
comptime STAMP = 64  # [64] call number that last used each slot
comptime CLOCK = 128  # calls so far
comptime MISSES = 129  # misses queued by the last call
comptime OVERFLOW = 130  # calls refused so far
comptime TOTAL_NEED = 131  # distinct experts requested so far
comptime TOTAL_MISS = 132  # misses so far
comptime MISS_SLOT = 136  # [64] slot filled by each miss
comptime MISS_EXPERT = 200  # [64] expert of each miss
comptime STATE_WIDTH = 264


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
    # One block of 64 threads. Thread t looks after expert t and slot t.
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
"""Blocks reading at once. More is slower: with 256, too many reads compete for the PCIe link (stage4/transfer.py)."""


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
def _gemv_block[
    dtype: DType, //, SWIGLU: Bool
](
    dst: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    src: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    pool: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    starts: ImmPointer[UInt32, ImmUntrackedOrigin],
    slot: Int,
    tile: Int,
    n: Int,
    k: Int,
    sums: MutPointer[Float32, MutUntrackedOrigin, address_space=.shared],
):
    """Computes MOE_TILE output columns for the tokens of the expert in `slot`.

    With SWIGLU, a source row holds two halves of `k` values, and the input is silu(first) * second.
    """
    comptime VEC = 16 // size_of[Scalar[dtype]]()
    var start = Int(starts[unsafe_offset=slot])
    var rows = Int(starts[unsafe_offset=slot + 1]) - start
    var tid = Int(thread_idx.x)
    var warp_at = tid // 32 * MOE_MAX_ROWS
    var n0 = tile * MOE_TILE
    var weights = pool.unsafe_offset((slot * n + n0) * k)
    var acc = SIMD[DType.float32, MOE_TILE](0)
    for r in range(rows):
        comptime for j in range(MOE_TILE):
            acc[j] = 0
        var row = src.unsafe_offset((start + r) * (2 * k if SWIGLU else k))
        for k0 in range(tid * VEC, k, MOE_THREADS * VEC):
            var x = row.unsafe_offset(k0).unsafe_load[width=VEC, alignment=16]().cast[DType.float32]()
            comptime if SWIGLU:
                var up = row.unsafe_offset(k + k0).unsafe_load[width=VEC, alignment=16]().cast[DType.float32]()
                x = x / (1 + exp(-x)) * up
            comptime for j in range(MOE_TILE):
                var w = weights.unsafe_offset(j * k + k0).unsafe_load[width=VEC, alignment=16]().cast[DType.float32]()
                comptime for i in range(VEC):
                    acc[j] += x[i] * w[i]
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
            dst[unsafe_offset=(start + r) * n + n0 + tid] = total.cast[dtype]()


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MOE_THREADS)))
@__name(t"expert_cache_moe_{STAGE}")
def _moe_kernel[
    dtype: DType, STAGE: Int
](
    y: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    h: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    x: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    pool_a: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    pool_b: MutPointer[Scalar[dtype], MutUntrackedOrigin],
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
            var pieces = (2 if STAGE == 0 else 1) * ffn * dim * size_of[Scalar[dtype]]() // 16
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
    var sums = unsafe_stack_allocation[MOE_WARPS * MOE_MAX_ROWS * MOE_TILE, Float32, address_space=.shared]()
    var sums_ptr = sums.unsafe_origin_cast[MutUntrackedOrigin]()
    if up:
        comptime if STAGE < 2:
            _gemv_block[False](h, x, pool_a.as_imm(), starts, slot, block // slots, 2 * ffn, dim, sums_ptr)
    else:
        comptime if STAGE > 0:
            _gemv_block[True](y, h.as_imm(), pool_b.as_imm(), starts, slot, block // slots, dim, ffn, sums_ptr)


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
    """

    @staticmethod
    def execute(
        y: Some[Output & Tensor],
        h: Some[Output & Tensor],
        x: Some[Input & Tensor],
        starts: Some[Input & Tensor],
        state: Some[MutableInput & Tensor],
        pool_a: Some[MutableInput & Tensor],
        pool_b: Some[MutableInput & Tensor],
        host_a: Some[Input & Tensor],
        host_b: Some[Input & Tensor],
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
        comptime D = type_of(x).dtype
        var pa = pool_a.to_tile_tensor[D]()
        var pb = pool_b.to_tile_tensor[D]()
        var num_slots = Int(pa.dim[0]())
        var dim = Int(pa.dim[2]())
        var ffn = Int(pb.dim[2]())
        var num_experts = Int(host_a.to_tile_tensor[D]().dim[0]())
        _ = _pool_bytes(pool_a, host_a, num_slots, num_experts)
        _ = _pool_bytes(pool_b, host_b, num_slots, num_experts)
        if Int(pa.dim[1]()) != 2 * ffn or Int(pb.dim[1]()) != dim:
            raise Error("expert_cache: the pools must be [slots, 2 * ffn, dim] and [slots, dim, ffn]")
        if dim % MOE_TILE != 0 or ffn % MOE_TILE != 0:
            raise Error("expert_cache: dim and ffn must be multiples of ", MOE_TILE)
        var state_row = state.to_tile_tensor[.int32]().unsafe_ptr().unsafe_offset(Int(layer) * STATE_WIDTH)
        var up_blocks = num_slots * (2 * ffn // MOE_TILE)
        var down_blocks = num_slots * (dim // MOE_TILE)

        comptime for STAGE in range(3):
            var host = (host_a.to_tile_tensor[D]().unsafe_ptr().as_imm().unsafe_bitcast[UInt8]().unsafe_origin_cast[ImmUntrackedOrigin]())
            comptime if STAGE == 1:
                host = host_b.to_tile_tensor[D]().unsafe_ptr().as_imm().unsafe_bitcast[UInt8]().unsafe_origin_cast[ImmUntrackedOrigin]()
            var grid = MOE_COPY_BLOCKS + up_blocks
            comptime if STAGE == 1:
                grid += down_blocks
            comptime if STAGE == 2:
                grid = down_blocks
            ctx.enqueue_function[_moe_kernel[D, STAGE]](
                y.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                h.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                x.to_tile_tensor[D]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                pa.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                pb.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                host,
                state_row.as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                starts.to_tile_tensor[.uint32]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                Int32(num_slots),
                Int32(dim),
                Int32(ffn),
                grid_dim=grid,
                block_dim=MOE_THREADS,
            )
