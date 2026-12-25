"""How much of the GPU's memory the engine takes, and how much RAM for conversations.

Left alone, MAX takes all that is free when it records a step, and nothing says how many experts would have fitted. So the engine
adds up what it needs, gives the rest to the experts, and tells MAX where to stop.
"""

import os
import subprocess

MIB = 1 << 20
SPARE = 300 * MIB  # left free for the screen and other programs
CONTEXT = 200 * MIB  # what CUDA takes for itself and the kernels' code
SLACK = 48 * MIB  # lost between the pieces
MANAGER = "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_"


def free():
    """Bytes of the GPU's memory that nobody uses. Asked before MAX starts, as MAX reads its limit when it does."""
    ask = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    return int(subprocess.run(ask, capture_output=True, text=True, check=True).stdout.split()[0]) * MIB


def fit(fixed, each, most, vram=None):
    """How many experts of each layer fit: `fixed` bytes are needed without any, `each` for one in every layer.

    `vram`: the most bytes to use; without it, all that is free but a little.
    """
    vram = vram or free() - SPARE
    slots = min(most, (vram - CONTEXT - SLACK - fixed) // each)
    if slots < 1:
        raise SystemExit(
            f"{vram // MIB} MiB of free VRAM are too few; {(fixed + CONTEXT + SLACK + each) // MIB} are needed"
        )
    os.environ[MANAGER + "SIZE"] = str(fixed + slots * each + SLACK)
    os.environ[MANAGER + "VMM_PAGE_MB"] = "2"  # it takes memory in pieces of this size
    return slots


def spare_ram(most=2048 * MIB, others=5 << 30):
    """How many bytes of RAM other conversations may take, once the experts are loaded: up to `most`, with `others` left for other programs.

    MAX takes such memory in pieces of 1.3 GB, so up to twice as much can go.
    """
    with open("/proc/meminfo") as f:
        lines = dict(line.split(":") for line in f)
    available = int(lines["MemAvailable"].split()[0]) << 10
    return max(min(most, (available - others) // 2), 0)
