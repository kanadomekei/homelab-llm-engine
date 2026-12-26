"""How many bytes of VRAM a model needs for each token that is read at once, besides its weights, experts and memories: `working` in models/.

Usage: pixi run test MODEL working    (the model must be prepared; the number in its definition need not be right yet)
"""

from std.sys import argv

from runtime.budget import CONTEXT, MANAGER, SPARE, free_vram
from runtime.engine import Engine, Settings
from runtime.model import Model
from base.system import *

comptime SLOTS = 4


def main() raises:
    var about = Model(String(argv()[1]), String(argv()[2]))
    var chunk = about.chunk
    var layers = len(about.expert_files)
    var experts = SLOTS * layers * (about.expert_bytes(0) + about.expert_bytes(1))
    var length = 4096
    about.set_length(length)
    var known = about.memory_bytes() + about.weight_bytes + experts
    var free = free_vram()
    set_variable(MANAGER + "SIZE", String(free - SPARE - CONTEXT))
    set_variable(MANAGER + "VMM_PAGE_MB", "2")  # then only what is needed is taken
    var written = about.working
    var e = Engine(about^, Settings(length, keep=0, slots=SLOTS))
    # No single token: to record that step, MAX takes all the room it may have
    for start in range(0, length, chunk):  # tokens that differ, so that all experts are in use
        var ids = List[Int]()
        for i in range(chunk):
            ids.append(1000 + (start + i) * 7919 % 50000)
        e.step(ids, start)
    var used = free - free_vram()
    print(t"{used // MIB} MiB in use, {known // MIB} of them for weights, {SLOTS} experts of each layer and {length} tokens")
    print(t"working = {(used - known - CONTEXT) // chunk}   ({written} in the definition)")
