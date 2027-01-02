"""Conversations on their way to the SSD and back. What a file looks like, and which one is replaced, is decided in disk.mojo."""

from base.system import File, Writer
from memory.disk import Disk, LEAST_SAVED, Match, SLOTS, write_all
from memory.ram import Ram
from memory.vram import Saved, Vram
from plan.places import Kept, LEAST, back_to, common, is_earlier_state, best_points


def load(mut vram: Vram, ram: Ram, disk: Disk, stored: Match) raises -> Bool:
    """Makes a conversation from the SSD the one in VRAM. If that fails, there is none."""
    vram.leave()
    var held: List[Int]
    try:
        held = _load(vram, ram, disk, stored)
    except problem:
        print("a conversation on the SSD cannot be used:", problem, flush=True)
        vram.leave()
        return False
    vram.now.held = held^
    return True


def _load(mut vram: Vram, ram: Ram, disk: Disk, stored: Match) raises -> List[Int]:
    """Returns the tokens that are in VRAM then."""
    ref about = disk.files[stored.file]
    ref layers = vram.layers
    var f = File(disk.path(about.slot))
    var place = about.data
    var n = len(about.tokens)
    var all = layers.shapes.far_bytes(n)
    for p in range(len(about.firsts)):
        all += layers.shapes.point_bytes(about.firsts[p], about.ends[p])
    if place + all != f.size():
        raise Error("its size does not fit its content")

    def read(l: Int, first: Int, end: Int, at: Int) raises {imm} -> Saved:
        """One layer's positions, which stand at byte `at` of the file."""
        var bytes = vram.layers.shapes.bytes(l, first, end)
        var buffer = vram.layers.gpu.enqueue_create_host_buffer[DType.uint8](bytes)
        if not f.read(buffer.as_span(), at):
            raise Error("cannot be read")
        return [buffer^]

    for l in layers.shapes.far:
        var one = read(l, 0, n, place)  # one at a time: there may not be RAM for all
        layers.copy(l, 0, stored.at, one[0], back=True)
        layers.gpu.synchronize()
        place += len(one[0])
        _ = one^
    for p in range(len(about.firsts)):
        var first = about.firsts[p]
        var end = about.ends[p]
        var bytes = layers.shapes.point_bytes(first, end)
        var fits = ram.used(vram) + bytes <= ram.limit and back_to(first, end, stored.at, layers.shapes.window) >= 0
        if fits or p == stored.point:
            var saved = Saved()
            var at = place
            for l in layers.shapes.near:
                saved.extend(read(l, first, end, at))
                at += layers.shapes.bytes(l, first, end)
            if p == stored.point:
                vram.return_to(stored.at, first, saved)
                vram.layers.gpu.synchronize()
            if fits:
                vram.now.points.append(vram.new_point(first, end, saved^))
        place += bytes
    return List[Int](about.tokens[: stored.at])


def store(mut vram: Vram, ram: Ram, mut disk: Disk, most: Int) raises -> Int:
    """Writes the last conversations to the SSD, the one in VRAM first, but no more than `most` that are new there. How many that were."""
    if not disk.folder:
        return 0
    vram.layers.gpu.synchronize()
    var written = 0
    var taken = List[Int]()
    if len(vram.now.held) >= LEAST_SAVED:
        var place = disk.slot_for(vram.now.held, taken)
        taken.append(place[0])
        if place[1]:
            var points = vram.points(vram.now.last_points())
            var k = vram.kept([], points^)
            var which = best_points(k, others_part(k, vram, ram, disk), vram.layers.shapes.window)
            write(vram, disk, place[0], k, which, from_vram=True)
            written += 1
    for copies in [False, True]:  # first those of which there is no newer state
        for i in range(len(ram.kept) - 1, -1, -1):
            if len(taken) == SLOTS or written >= most:
                return written
            ref k = ram.kept[i]
            if len(k.tokens) < LEAST_SAVED or is_earlier_state(k.asked, len(k.tokens), common(k.tokens, vram.now.held)):
                continue  # an earlier state of the one in VRAM
            if copies != is_nearly_in_a_newer_one(vram, ram, i):
                continue
            var place = disk.slot_for(k.tokens, taken, replace=not copies)
            if place[0] < 0:
                continue  # a file may be all that is left of another conversation
            taken.append(place[0])
            if place[1]:
                var which = best_points(k, others_part(k, vram, ram, disk), vram.layers.shapes.window)
                write(vram, disk, place[0], k, which)
                written += 1
    return written


def is_nearly_in_a_newer_one(vram: Vram, ram: Ram, i: Int) -> Bool:
    """Whether only a few tokens of this conversation in RAM are in no other that was used after it."""
    ref tokens = ram.kept[i].tokens
    var same = common(tokens, vram.now.held)
    for j in range(i + 1, len(ram.kept)):
        same = max(same, common(tokens, ram.kept[j].tokens))
    return len(tokens) - same < LEAST


def others_part(k: Kept[Saved], vram: Vram, ram: Ram, disk: Disk) -> List[Int]:
    """The places where other conversations part from this one, as far as they are worth going back to. Its own states are no others."""
    var out = List[Int]()
    if k.shared >= LEAST_SAVED:
        out.append(k.shared)  # that one may be gone

    def look(tokens: List[Int], asked: Int) {mut out, imm}:
        var same = common(k.tokens, tokens)
        var own = is_earlier_state(k.asked, len(k.tokens), same) or is_earlier_state(asked, len(tokens), same)
        if same >= LEAST_SAVED and not own and same not in out:
            out.append(same)

    look(vram.now.held, vram.now.asked)
    for i in range(len(ram.kept) - 1, -1, -1):
        look(ram.kept[i].tokens, ram.kept[i].asked)
    for file in disk.files:
        look(file.tokens, file.asked)
    return out^


def write(vram: Vram, mut disk: Disk, slot: Int, k: Kept[Saved], which: List[Int], from_vram: Bool = False) raises:
    """`which`: of its return points. `from_vram`: `k` is the conversation there, and has no `saved`."""
    ref layers = vram.layers
    var n = len(k.tokens)
    var firsts = List[Int]()
    var ends = List[Int]()
    var bytes = layers.shapes.far_bytes(n)
    for i in which:
        ref p = k.points[i]
        firsts.append(p.first)
        ends.append(p.end)
        bytes += layers.shapes.point_bytes(p.first, p.end)

    def content(mut w: Writer) raises {imm}:
        write_all(w, k.saved)
        if from_vram:
            for l in layers.shapes.far:
                var one = layers.saved([l], 0, n)  # one at a time: there may not be RAM for all
                layers.gpu.synchronize()
                write_all(w, one)
        for point in which:
            ref p = k.points[point]
            for i in range(len(layers.shapes.near)):
                layers.write(w, layers.shapes.near[i], p.first, p.end, p.saved[i])

    layers.gpu.synchronize()
    disk.write(slot, k.tokens, k.asked, firsts, ends, bytes, content)
    disk.look_at(slot)
