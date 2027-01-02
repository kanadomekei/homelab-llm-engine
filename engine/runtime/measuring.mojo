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


comptime CHANGE = 16 * MIB  # so little of what other programs have does not matter: about 8 kB for each token


def working_bytes(free: Int, left: Int, known: Int, chunk: Int, others: Int = 0) raises -> Int:
    """What a step needs for each of the `chunk` tokens that it reads at once. `free` bytes of the GPU's memory there were before, `left` are
    left, and `known` of what is gone are for other things. If another program takes or gives back some meanwhile, the number is wrong, and
    nobody would notice later. `others`: so much more those have now that compute, such as another engine. The screen's are not among them:
    of those only what cannot be is refused, and a small change stays unseen."""
    if abs(others) > CHANGE:
        raise Error("another program has taken or given back ", abs(others) // MIB, " MiB of the GPU's memory meanwhile. Try again")
    var used = free - left
    var working = used - known - CONTEXT
    if working <= 0:
        raise Error("this needed no more of the GPU's memory than the weights alone: another program must have given some back meanwhile. Try again")
    if used > free - SPARE:  # MAX may not take that much
        raise Error("more of the GPU's memory is in use than the engine may take: another program must have taken some meanwhile. Try again")
    return working // chunk + 1


def measure(var about: Prepared) raises:
    """Writes it beside the model's other files."""
    var gpu = Gpu()
    var chunk = about.chunk
    var file = about.folder + MEASURED
    about.set_length(LENGTH)
    var slots = min(SLOTS, about.experts)
    var known = without_experts(about.memories, about.weight_bytes) + slots * about.slot_bytes()
    var others = gpu.others()
    var free = gpu.free()
    allow(free - SPARE - CONTEXT)
    var e = Engine(about^, Settings(LENGTH, keep=0, slots=slots, empty=True))
    # No single token: to record that step, MAX takes all the room it may have
    for start in range(0, LENGTH, chunk):  # tokens that differ, so that all experts are in use
        var ids = List[Int]()
        for i in range(chunk):
            ids.append(1000 + (start + i) * 7919 % 50000)
        e.step(ids, start)
    var left = gpu.free()
    var working = working_bytes(free, left, known, chunk, gpu.others() - others)
    print(t"{(free - left) // MIB} MiB in use, {known // MIB} of them for weights, {slots} experts of each layer and {LENGTH} tokens: {working} bytes for each token that is read at once", flush=True)
    var new = file + ".new"
    with open(new, "w") as f:
        f.write(String('{"working": ', working, "}\n"))
    rename_file(new, file)
    _ = e^
