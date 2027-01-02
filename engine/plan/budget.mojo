"""How much of the GPU's memory goes to what, and how much RAM conversations may take.

Left alone, MAX takes all that is free when it records a step, and nothing says how many experts would have fitted. So the engine adds up
what it needs, gives the rest to the experts, and tells MAX where to stop.
"""

from base.system import MIB
from plan.shapes import Memory, Shapes

comptime LOST = 48 * MIB  # of the GPU's memory, lost between the pieces
comptime MOST_KEPT = 2048 * MIB  # RAM for other conversations
comptime FOR_OTHERS = 5 << 30  # RAM that stays for other programs


# The GPU's memory


def without_experts(memories: List[Memory], weights: Int, *, drafts: Bool = False, step: Int = 0) -> Int:
    """Bytes of all that is there besides the experts: `weights`, what the layers remember, and `step`, what MAX needs while it computes.
    `drafts`: tokens are tried that may be wrong, for which the memories of fixed size are there twice (Layers.mark)."""
    var out = weights + step
    for m in memories:
        out += m.size() * (2 if drafts and m.fixed() else 1)
    return out


def experts_that_fit(free: Int, context: Int, fixed: Int, each: Int, most: Int) raises -> Int:
    """How many experts of each layer fit into `free` bytes: `context` are for CUDA, `fixed` are needed without any expert, and `each` for one in
    every layer. 0 if the model has none."""
    var room = free - context - LOST - fixed
    var slots = min(most, max(room, 0) // each) if most else 0
    if room < 0 or slots < min(most, 1):
        raise Error(free // MIB, " MiB of free VRAM are too few; ", (fixed + context + LOST + each) // MIB, " are needed")
    return slots


def for_max(fixed: Int, slots: Int, each: Int) -> Int:
    """How much of it MAX may take then."""
    return fixed + slots * each + LOST


# RAM


def ram_limit(now: Int, used: Int, available: Int, point: Int, needs_points: Bool) -> Int:
    """How many bytes of RAM other conversations may take, if they may take `now` so far and have `used`: up to 2 GB, with 5 GB left for other
    programs. Never less than before: MAX gives nothing back.

    MAX takes such memory in pieces of 1.3 GB, so up to twice as much can go: of what is `available` it is only half. `needs_points`: the
    model goes on from return points only, of `point` bytes each. Without room for two, it would read every question from the beginning.
    """
    var can = min(MOST_KEPT, used + max(available - FOR_OTHERS, 0) // 2)
    return max(now, can, 2 * point if needs_points else 0)


def reads_between_points(shapes: Shapes, limit: Int) -> Int:
    """The less RAM, the fewer return points a long prompt gets."""
    return 1 + 32 * shapes.one_point() // max(limit, 1)
