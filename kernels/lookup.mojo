"""Finds the experts a step needs and copies the missing ones into VRAM.

1. resolve: marks the experts in use, finds them in the slot table, and gives each missing
   expert the least recently used slot that this call does not need.
2. copy: reads each missing expert straight from pinned host memory into its slot.

`expert_cache.moe` (experts.mojo) uses them. If a call needs more distinct experts than there are slots, it changes nothing, returns -1 for every slot,
and counts the call in the state's OVERFLOW.

The design follows `max/kernels/src/kv_cache/hisparse.mojo` in modular/modular, Copyright (c) 2026, Modular Inc.,
licensed under the Apache License v2.0 with LLVM Exceptions. This file is under the same license; see LICENSE.
"""

from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, thread_idx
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


# The copying itself is in experts.mojo, by this many threads
comptime COPY_BLOCK = 256
comptime COPY_GRID = 16
"""Blocks reading at once. More is slower: with 256, too many reads compete for the PCIe link."""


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
