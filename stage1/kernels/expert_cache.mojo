"""An LRU expert cache: finds the experts a step needs and copies the missing ones into VRAM.

All expert weights live in pinned host memory. The GPU holds a pool with fewer slots per layer.

- `expert_cache.fetch`: one pool for all layers, as plain bytes (stage 1).
- `expert_cache.fetch_pair`: one layer whose experts are two matrices, each with its own pool (stage 3).
- `expert_cache.matmul`: MAX's grouped matmul, reading its weights straight from a pool.

A fetch runs two kinds of GPU kernel:

1. resolve: marks the experts in use, finds them in the slot table, and gives each missing
   expert the least recently used slot that this call does not need.
2. copy: reads each missing expert straight from pinned host memory into its slot.

It returns the slot of every requested expert. The CPU never waits for the GPU.
If a call needs more distinct experts than there are slots, nothing is changed, every returned
slot is -1, and the state's OVERFLOW counter goes up: the caller must split its input.

The design follows `max/kernels/src/kv_cache/hisparse.mojo` in modular/modular, Copyright (c) 2026, Modular Inc.,
licensed under the Apache License v2.0 with LLVM Exceptions. This file is under the same license; see LICENSE.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from linalg.grouped_matmul import grouped_matmul
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.sync import barrier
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
comptime COPY_GRID = 256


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


@extensibility.register("expert_cache.fetch_pair")
struct ExpertCacheFetchPair:
    """Like `expert_cache.fetch` for one layer whose experts are two matrices, each with its own pool."""

    @staticmethod
    def execute(
        slots: Some[Output & Tensor],
        experts: Some[Input & Tensor],
        state: Some[MutableInput & Tensor],
        pool_a: Some[MutableInput & Tensor],
        pool_b: Some[MutableInput & Tensor],
        host_a: Some[Input & Tensor],
        host_b: Some[Input & Tensor],
        layer: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(slots), TileTensorable)
        comptime assert conforms_to(type_of(experts), TileTensorable)
        comptime assert conforms_to(type_of(state), TileTensorable)
        comptime assert conforms_to(type_of(pool_a), TileTensorable)
        comptime assert conforms_to(type_of(pool_b), TileTensorable)
        comptime assert conforms_to(type_of(host_a), TileTensorable)
        comptime assert conforms_to(type_of(host_b), TileTensorable)
        comptime assert type_of(experts).rank == 2 and type_of(state).rank == 2
        comptime assert ctx.target.is_gpu(), "expert_cache.fetch_pair runs on the GPU"
        comptime A = type_of(pool_a).dtype
        comptime B = type_of(pool_b).dtype

        var experts_t = experts.to_tile_tensor[.int32]()
        var state_t = state.to_tile_tensor[.int32]()
        var pa = pool_a.to_tile_tensor[A]()
        var pb = pool_b.to_tile_tensor[B]()
        var ha = host_a.to_tile_tensor[A]()
        var hb = host_b.to_tile_tensor[B]()
        var num_slots = Int(pa.dim[0]())
        var num_experts = Int(ha.dim[0]())
        var size_a = _pool_bytes(pool_a, host_a, num_slots, num_experts)
        var size_b = _pool_bytes(pool_b, host_b, num_slots, num_experts)
        if Int(state_t.dim[1]()) != STATE_WIDTH or Int(layer) >= Int(state_t.dim[0]()):
            raise Error("expert_cache: bad state shape or layer")
        var count = Int(experts_t.dim[0]()) * Int(experts_t.dim[1]())
        if count == 0:
            return

        var state_row = state_t.unsafe_ptr().unsafe_offset(Int(layer) * STATE_WIDTH)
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
            pa.unsafe_ptr().unsafe_bitcast[UInt8](),
            ha.unsafe_ptr().as_imm().unsafe_bitcast[UInt8](),
            state_row.as_imm(),
            size_a,
            ctx,
        )
        _copy(
            pb.unsafe_ptr().unsafe_bitcast[UInt8](),
            hb.unsafe_ptr().as_imm().unsafe_bitcast[UInt8](),
            state_row.as_imm(),
            size_b,
            ctx,
        )


@extensibility.register("expert_cache.matmul")
struct ExpertCacheMatmul:
    """`matmul.grouped.ragged` with its weights read straight from a pool, which is a mutable buffer."""

    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        pool: Some[MutableInput & Tensor],
        starts: Some[Input & Tensor],
        ids: Some[Input & Tensor],
        stats: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(pool), TileTensorable)
        comptime assert conforms_to(type_of(starts), TileTensorable)
        comptime assert conforms_to(type_of(ids), TileTensorable)
        comptime assert conforms_to(type_of(stats), TileTensorable)
        grouped_matmul(
            c.to_tile_tensor[type_of(c).dtype](),
            a.to_tile_tensor[type_of(a).dtype]().as_imm(),
            pool.to_tile_tensor[type_of(pool).dtype]().as_imm(),
            starts.to_tile_tensor[.uint32]().as_imm(),
            ids.to_tile_tensor[.int32]().as_imm(),
            stats.to_tile_tensor[.uint32]().as_imm(),
            ctx,
        )
