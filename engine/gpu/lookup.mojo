"""Finds the experts a step needs and copies the missing ones into VRAM.

1. resolve: marks the experts in use, finds them in the slot table, and gives each missing
   expert the least recently used slot that this call does not need.
2. copy: reads each missing expert straight from pinned host memory into its slot.

`expert_cache.fetch` does both for one pool of plain bytes that all layers share: the simplest form, for tests.
If a call needs more distinct experts than there are slots, it changes nothing, returns -1 for every slot,
and counts the call in the state's OVERFLOW.

The design follows `max/kernels/src/kv_cache/hisparse.mojo` in modular/modular, Copyright (c) 2026, Modular Inc.,
licensed under the Apache License v2.0 with LLVM Exceptions. This file is under the same license; see LICENSE.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.sync import barrier
from std.memory import unsafe_stack_allocation
from std.utils import StaticTuple

from .state import *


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
