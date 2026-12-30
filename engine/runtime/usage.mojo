"""Which experts were used most, from one start of the engine to the next. Without it a new engine has no experts in VRAM, and brings each one
over when it is first needed. With it, the slots are filled before the first question comes.

The kernels count the use (kernels/experts/lookup.mojo); here the numbers only go to a file and back. A file that is not whole, or that comes
from another preparation of the model, is as good as none:

    whole numbers of 64 bits     MAGIC, the model, how many layers
    for each layer               its row of the cache's state, up to and with CLOCK (shared/cache_state.mojo), in 32 bits
"""

from std.memory import bitcast

from base.system import File, NUMBER, Writer, remove_file, rename_file
from runtime.experts import Experts
from runtime.prepared import Prepared
from shared.cache_state import CLOCK, OWNER, STATE_WIDTH, WORTH

comptime MAGIC = 0x31455355  # another number for another form of these files
comptime KEPT = CLOCK + 1  # numbers of a row
comptime NAME = "/experts.use"


def save_usage(e: Experts, about: Prepared, folder: String) raises:
    """Notes it in `folder`, "" for nowhere."""
    if not folder or e.stay or not len(e.here):
        return
    var state = e.state_now()
    var path = folder + NAME
    var head: List[Int64] = [MAGIC, Int64(about.identity), Int64(e.layers)]
    try:
        var w = Writer(path + ".new")
        w.write(Int(head.unsafe_ptr()), len(head) * 8)
        for l in range(e.layers):
            w.write(Int(state.unsafe_ptr()) + l * STATE_WIDTH * NUMBER, KEPT * NUMBER)
        _ = w^
        rename_file(path + ".new", path)
    except problem:
        remove_file(path + ".new")
        raise problem^
    _ = head^
    _ = state^


def bring_most_used(mut e: Experts, about: Prepared, folder: String) raises -> Int:
    """Fills every layer's slots with the experts that were used most, and returns how many that are. Nobody may use the GPU meanwhile."""
    if not folder or e.stay or not len(e.here):
        return 0
    var kept = List[Int32](length=e.layers * KEPT, fill=0)
    try:
        var f = File(folder + NAME)
        var head = List[Int64](length=3, fill=0)
        if f.size() != 24 + len(kept) * NUMBER or not f.read(Int(head.unsafe_ptr()), 24, 0):
            return 0
        if Int(head[0]) != MAGIC or Int(head[1]) != about.identity or Int(head[2]) != e.layers:
            return 0
        if not f.read(Int(kept.unsafe_ptr()), len(kept) * NUMBER, 24):
            return 0
    except:
        return 0  # there is none yet
    var state = e.state_now()
    var brought = 0
    for l in range(len(e.here) // 2):
        var layer = about.first_with_experts + l
        var row = layer * STATE_WIDTH
        var best = most_used(Span(kept)[layer * KEPT + WORTH : layer * KEPT + WORTH + about.experts], e.slots)
        for i in range(KEPT):
            state[row + i] = kept[layer * KEPT + i] if i >= WORTH else 0
        for slot in range(len(best)):
            state[row + OWNER + slot] = Int32(best[slot] + 1)
            e.bring(l, best[slot], slot)
        brought += len(best)
    e.state.enqueue_copy_from(state)
    e.gpu.synchronize()
    return brought


def most_used(worth: Span[Int32, _], most: Int) -> List[Int]:
    """Up to `most` experts, the most used first. One that was never used is not among them: its number is 0."""
    var out = List[Int]()
    for i in range(len(worth)):
        if worth[i] != 0:
            out.append(i)

    def before(a: Int, b: Int) {imm} -> Bool:
        return bitcast[DType.float32](worth[a]) > bitcast[DType.float32](worth[b])

    sort(out, before)
    if len(out) > most:
        out.shrink(most)
    return out^
