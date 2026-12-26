"""How much of the GPU's memory the engine takes, and how much RAM for conversations.

Left alone, MAX takes all that is free when it records a step, and nothing says how many experts would have fitted. So the engine adds up
what it needs, gives the rest to the experts, and tells MAX where to stop.
"""

from std.ffi import OwnedDLHandle

from base.system import MIB, read_text, set_variable

comptime SPARE = 300 * MIB  # left free for the screen and other programs
comptime CONTEXT = 200 * MIB  # what CUDA takes for itself and the kernels' code
comptime LOST = 48 * MIB  # lost between the pieces
comptime MANAGER = "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_"


def free_vram() raises -> Int:
    """Bytes of the first GPU's memory that nobody uses, from NVIDIA's management library. Asked before MAX starts."""
    var nvml = OwnedDLHandle("libnvidia-ml.so.1")
    if nvml.call["nvmlInit_v2", Int32]() != 0:
        raise Error("NVIDIA's driver does not answer")
    var device: List[Int] = [0]
    var sizes: List[Int] = [0, 0, 0]  # all, free, used
    _ = nvml.call["nvmlDeviceGetHandleByIndex_v2", Int32](UInt32(0), Int(device.unsafe_ptr()))
    var bad = nvml.call["nvmlDeviceGetMemoryInfo", Int32](device[0], Int(sizes.unsafe_ptr()))
    _ = nvml.call["nvmlShutdown", Int32]()
    if bad:
        raise Error("the GPU does not say how much memory is free")
    return sizes[1]


def fit(fixed: Int, each: Int, most: Int, vram: Int) raises -> Int:
    """How many experts of each layer fit: `fixed` bytes are needed without any, `each` for one in every layer.

    `vram`: the most bytes to use; 0 for all that is free but a little.
    """
    var room = vram if vram else free_vram() - SPARE
    var slots = min(most, (room - CONTEXT - LOST - fixed) // each)
    if slots < 1:
        raise Error(room // MIB, " MiB of free VRAM are too few; ", (fixed + CONTEXT + LOST + each) // MIB, " are needed")
    set_variable(MANAGER + "SIZE", String(fixed + slots * each + LOST))
    set_variable(MANAGER + "VMM_PAGE_MB", "2")  # it takes memory in pieces of this size
    return slots


def spare_ram() raises -> Int:
    """How many bytes of RAM other conversations may take, once the experts are loaded: up to 2 GB, with 5 GB left for other programs.

    MAX takes such memory in pieces of 1.3 GB, so up to twice as much can go.
    """
    for line in read_text("/proc/meminfo").split("\n"):
        if line.startswith("MemAvailable:"):
            var available = atol(String(line).split(":")[1].replace("kB", "").strip()) << 10
            return max(min(2048 * MIB, (available - (5 << 30)) // 2), 0)
    return 0
