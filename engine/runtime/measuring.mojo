"""How much of the GPU's memory a step needs besides the weights, experts and memories, for each token that is read at once. MAX does not say
it, and it is another number for every model and every GPU. So it is measured once, when the model has been prepared."""

from base.system import *
from device import CONTEXT, Gpu, SPARE
from plan.budget import without_experts
from runtime.engine import Engine, Settings
from runtime.max_c import allow
from runtime.prepared import MEASURED, Prepared

comptime SLOTS = 4
comptime LENGTH = 4096


def measure(var about: Prepared) raises:
    """Writes it beside the model's other files."""
    var gpu = Gpu()
    var chunk = about.chunk
    var file = about.folder + MEASURED
    about.set_length(LENGTH)
    var slots = min(SLOTS, about.experts)
    var known = without_experts(about.memories, about.weight_bytes) + slots * about.slot_bytes()
    var free = gpu.free()
    allow(free - SPARE - CONTEXT)
    var e = Engine(about^, Settings(LENGTH, keep=0, slots=slots, empty=True))
    # No single token: to record that step, MAX takes all the room it may have
    for start in range(0, LENGTH, chunk):  # tokens that differ, so that all experts are in use
        var ids = List[Int]()
        for i in range(chunk):
            ids.append(1000 + (start + i) * 7919 % 50000)
        e.step(ids, start)
    var used = free - gpu.free()
    var working = max(used - known - CONTEXT, 0) // chunk + 1
    print(t"{used // MIB} MiB in use, {known // MIB} of them for weights, {slots} experts of each layer and {LENGTH} tokens: {working} bytes for each token that is read at once", flush=True)
    var new = file + ".new"
    with open(new, "w") as f:
        f.write(String('{"working": ', working, "}\n"))
    rename_file(new, file)
    _ = e^
