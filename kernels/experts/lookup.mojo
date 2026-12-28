"""Finds the experts a step needs and copies the missing ones into VRAM.

1. resolve: marks the experts in use, finds them in the slot table, and gives each missing
   expert a slot that this call does not need: the one whose expert has been used least.
2. copy: reads each missing expert straight from pinned host memory into its slot.

How much an expert has been used is a sum over the tokens that used it, in which each counts FADE times as much as the one after it. With 1
only the number of uses would count, with 0 only the last one (LRU, which copies up to 10% more: docs/log/inkling.md). To fade all sums at
every token would be much to write, so what is kept is the logarithm of the sum as if later tokens counted ever more: comparing two gives
the same.

`expert_cache.moe` (moe.mojo) uses them. If a call needs more distinct experts than there are slots, the others wait for another pass.

The design follows `max/kernels/src/kv_cache/hisparse.mojo` in modular/modular, Copyright (c) 2026, Modular Inc.,
licensed under the Apache License v2.0 with LLVM Exceptions. This file is under the same license; see LICENSE.
"""

from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.sync import barrier
from std.math import exp2, log2
from std.memory import bitcast, unsafe_stack_allocation
from std.utils import StaticTuple

from ..pointers import as_imm, as_mut
from shared.cache_state import *

comptime FADE = Float32(0.98)
comptime GROWTH = Float32(0.029146346)  # -log2(FADE)
comptime NEVER = Float32.min_finite  # an empty slot's worth
comptime STAYS = Float32.max_finite  # that of one which this call uses


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MAX_EXPERTS)))
@__name("expert_cache_resolve")
def _resolve_kernel(
    starts: ImmPointer[Int32, ImmUntrackedOrigin],
    state: MutPointer[Int32, MutUntrackedOrigin],
    num_experts_arg: Int32,
    num_slots_arg: Int32,
    tokens: Int32,
    turn: Int32,
):
    # One block of MAX_EXPERTS threads. Thread t looks after expert t and slot t.
    # `starts` is the first row of each expert's tokens, and `turn` counts the passes.
    var t = Int(thread_idx.x)
    var num_experts = Int(num_experts_arg)
    var num_slots = Int(num_slots_arg)
    var most = max(num_experts, num_slots)
    var need = unsafe_stack_allocation[MAX_EXPERTS, Int32, address_space=.shared]()
    var where_is = unsafe_stack_allocation[MAX_EXPERTS, Int32, address_space=.shared]()
    var worth = unsafe_stack_allocation[MAX_EXPERTS, Float32, address_space=.shared]()
    var victim = unsafe_stack_allocation[MAX_EXPERTS, Int32, address_space=.shared]()

    need[unsafe_offset=t] = 0
    where_is[unsafe_offset=t] = -1
    victim[unsafe_offset=t] = -1
    var owner = Int32(0)
    if t < num_slots:
        owner = state[unsafe_offset=OWNER + t]
    var clock = state[unsafe_offset=CLOCK] + (tokens if turn == 0 else 0)
    barrier()

    # 1. Mark the experts in use.
    if t < num_experts:
        if turn == 0:
            var uses = starts[unsafe_offset=t + 1] - starts[unsafe_offset=t]
            need[unsafe_offset=t] = Int32(1) if uses > 0 else Int32(0)
            if uses > 0:
                # as if these tokens had come one by one, and the expert's were spread evenly among them
                var steps = (1 - exp2(-GROWTH * Float32(tokens))) / (1 - FADE) if tokens > 1 else Float32(1)
                var new = GROWTH * Float32(clock) + log2(steps * Float32(uses) / Float32(tokens))
                var old = bitcast[DType.float32](state[unsafe_offset=WORTH + t])
                var sum = max(new, old) + log2(1 + exp2(-abs(new - old)))
                state[unsafe_offset=WORTH + t] = bitcast[DType.int32](sum)
        else:
            need[unsafe_offset=t] = state[unsafe_offset=PENDING + t]
    barrier()

    # 2. Hits. Their slots stay; every other one is worth what its expert is.
    var mine = STAYS
    if t < num_slots:
        if owner > 0 and need[unsafe_offset=Int(owner) - 1] == 1:
            where_is[unsafe_offset=Int(owner) - 1] = Int32(t)
        else:
            mine = bitcast[DType.float32](state[unsafe_offset=WORTH + Int(owner) - 1]) if owner > 0 else NEVER
    worth[unsafe_offset=t] = mine
    barrier()

    # 3. Number the misses by expert and the other slots from the least worth on.
    var needed = 0
    var misses = 0
    var miss_rank = 0
    var slot_rank = 0
    var need_rank = 0
    for j in range(most):
        if need[unsafe_offset=j] == 1:
            needed += 1
            if where_is[unsafe_offset=j] < 0:
                misses += 1
                if j < t:
                    miss_rank += 1
            elif j < t:
                need_rank += 1
        var other = worth[unsafe_offset=j]
        if other < mine or (other == mine and j < t):
            slot_rank += 1
    var room = num_slots - (needed - misses)  # the hits keep their slots
    var is_miss = need[unsafe_offset=t] == 1 and where_is[unsafe_offset=t] < 0
    var waits = is_miss and miss_rank >= room
    is_miss = is_miss and not waits
    need_rank += min(miss_rank, room)
    barrier()
    if mine != STAYS:
        victim[unsafe_offset=slot_rank] = Int32(t)
    barrier()

    # 4. Give each miss a slot and queue its copy.
    if is_miss:
        var slot = victim[unsafe_offset=miss_rank]
        where_is[unsafe_offset=t] = slot
        state[unsafe_offset=OWNER + Int(slot)] = Int32(t + 1)
        state[unsafe_offset=MISS_SLOT + miss_rank] = slot
        state[unsafe_offset=MISS_EXPERT + miss_rank] = Int32(t)
    if need[unsafe_offset=t] == 1 and not waits:
        state[unsafe_offset=USED_SLOT + need_rank] = where_is[unsafe_offset=t]
    state[unsafe_offset=PENDING + t] = Int32(1) if waits else Int32(0)
    if t == 0:
        misses = min(misses, room)
        state[unsafe_offset=CLOCK] = clock
        state[unsafe_offset=MISSES] = Int32(misses)
        state[unsafe_offset=USED] = Int32(num_slots - room + misses)
        if turn == 0:
            state[unsafe_offset=TOTAL_NEED] = state[unsafe_offset=TOTAL_NEED] + Int32(needed)
        state[unsafe_offset=TOTAL_MISS] = state[unsafe_offset=TOTAL_MISS] + Int32(misses)


# The copying itself is in moe.mojo, by this many threads
comptime COPY_BLOCK = 256
comptime COPY_GRID = 16
"""Blocks reading at once. More is slower: with 256, too many reads compete for the PCIe link."""


def _resolve(
    starts: ImmPointer[Int32, _],
    state_row: MutPointer[Int32, _],
    num_experts: Int,
    num_slots: Int,
    tokens: Int,
    ctx: DeviceContext,
    turn: Int,
) raises:
    if num_slots > MAX_EXPERTS or num_experts > MAX_EXPERTS:
        raise Error("expert_cache: at most ", MAX_EXPERTS, " experts and slots per layer")
    ctx.enqueue_function[_resolve_kernel](
        as_imm(starts),
        as_mut(state_row),
        Int32(num_experts),
        Int32(num_slots),
        Int32(tokens),
        Int32(turn),
        grid_dim=1,
        block_dim=MAX_EXPERTS,
    )
