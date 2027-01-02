"""How much of the GPU's memory the engine takes, and how much RAM for conversations.

Left alone, MAX takes all that is free when it records a step, and nothing says how many experts would have fitted. So the engine adds up
what it needs, gives the rest to the experts, and tells MAX where to stop.
"""

from base.system import MIB, read_text, set_variable
from device import CONTEXT, Gpu, SPARE

comptime LOST = 48 * MIB  # lost between the pieces
comptime MOST_KEPT = 2048 * MIB  # RAM for other conversations
comptime FOR_OTHERS = 5 << 30  # RAM that stays for other programs
comptime MANAGER = "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_"


def allow(bytes: Int):
    """How much of the GPU's memory MAX may take. It must be said before MAX starts."""
    set_variable(MANAGER + "SIZE", String(bytes))
    set_variable(MANAGER + "VMM_PAGE_MB", "2")  # it takes memory in pieces of this size


def fit(gpu: Gpu, fixed: Int, each: Int, most: Int, vram: Int) raises -> Int:
    """How many experts of each layer fit: `fixed` bytes are needed without any, `each` for one in every layer. 0 if the model has none.

    `vram`: the most bytes to use; 0 for all that is free but a little.
    """
    var room = (vram if vram else gpu.free() - SPARE) - CONTEXT - LOST - fixed
    var slots = min(most, max(room, 0) // each) if most else 0
    if room < 0 or slots < min(most, 1):
        raise Error((room + CONTEXT + LOST + fixed) // MIB, " MiB of free VRAM are too few; ", (fixed + CONTEXT + LOST + each) // MIB, " are needed")
    allow(fixed + slots * each + LOST)
    return slots


def ram_limit(now: Int, used: Int, available: Int, point: Int, needs_points: Bool) -> Int:
    """How many bytes of RAM other conversations may take, if they may take `now` so far and have `used`: up to 2 GB, with 5 GB left for other
    programs. Never less than before: MAX gives nothing back.

    MAX takes such memory in pieces of 1.3 GB, so up to twice as much can go: of what is `available` it is only half. `needs_points`: the
    model goes on from return points only, of `point` bytes each. Without room for two, it would read every question from the beginning.
    """
    var can = min(MOST_KEPT, used + max(available - FOR_OTHERS, 0) // 2)
    return max(now, can, 2 * point if needs_points else 0)


def available_ram() -> Int:
    """What programs can still take, in bytes; 0 if Linux does not say it."""
    try:
        for line in read_text("/proc/meminfo").split("\n"):
            if line.startswith("MemAvailable:"):
                return atol(String(line).split(":")[1].replace("kB", "").strip()) << 10
    except:
        pass
    return 0
