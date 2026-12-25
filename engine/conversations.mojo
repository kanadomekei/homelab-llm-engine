"""Conversations that make way for another one go to RAM, and come back from there instead of being read again.

A token's keys and values depend only on the tokens up to it, so whatever two conversations have in common needs reading once. Moving
8,000 tokens takes about 15 ms, reading them again more than a second.

Layers that see only the last `window` tokens keep little more than those, in a circle. To go back further, the engine leaves return
points: the window before a position, saved to RAM just before new tokens would overwrite it.

Layers with linear attention have a memory of fixed size that every token changes: a window of 0 positions. They go on only from where
they are, or from a return point. The next question often begins a little before the end of the last one (the template's words that start
an answer are not repeated), so the engine makes a stop there, `tail` tokens before the end, and leaves one.

Programs begin every conversation with the same long instructions. Where those end shows only when a second conversation parts from the
first: if there is no way back to that place, it is read once more, and gets a return point this time (`shared`).
"""

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from std.collections import Set

from model import Memory
from system import File, Writer, make_dir, rename_file

comptime Here = DeviceBuffer[DType.uint8]
comptime There = HostBuffer[DType.uint8]
comptime SLACK = 32  # the next question may write the last one's end differently, so a return point reaches back a little further
comptime TAIL = 4  # tokens that start an answer and may be missing or different later, for layers with linear attention
comptime LEAST = 256  # a conversation that would lose fewer tokens than this is not worth a move
comptime DISK_MAGIC = Int64(0x4B56434143484531)  # "KVCACHE1"
comptime DISK_MIN = 512  # prefixes shorter than this are faster to recompute than to save/load
comptime DISK_SLOTS = 4  # rotating prefix files on SSD per model


def common(a: List[Int], b: List[Int]) -> Int:
    """How many tokens at the beginning are the same."""
    var n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


struct Point(Copyable, Movable):
    """The layers with a window, from position `first` to `end`, in RAM. Copies share what is saved, and have the same `number`."""

    var first: Int
    var end: Int
    var saved: List[There]
    var number: Int

    def __init__(out self, first: Int, end: Int, var saved: List[There], number: Int):
        self.first = first
        self.end = end
        self.saved = saved^
        self.number = number

    def back_to(self, position: Int, window: Int) -> Int:
        """The latest position up to `position` that these layers can go on from, or -1."""
        var at = min(position, self.end)
        return at if self.first == 0 or at >= self.first + window else -1


struct Kept(Copyable, Movable):
    """A whole conversation in RAM. `saved` are the layers that see everything."""

    var tokens: List[Int]
    var saved: List[There]
    var points: List[Point]

    def __init__(out self, var tokens: List[Int], var saved: List[There], var points: List[Point]):
        self.tokens = tokens^
        self.saved = saved^
        self.points = points^


def size(buffers: List[There]) -> Int:
    var out = 0
    for b in buffers:
        out += len(b)
    return out


struct Found(Copyable, Movable):
    """Where the beginning of a question is: so many tokens, in the conversation `kept` (-1: the one in VRAM), with its return point
    `point` (-1: none is needed)."""

    var tokens: Int
    var kept: Int
    var point: Int

    def __init__(out self, tokens: Int, kept: Int, point: Int):
        self.tokens = tokens
        self.kept = kept
        self.point = point


struct Conversations(Movable):
    var gpu: DeviceContext[]
    var held: List[Int]  # the tokens whose keys and values are in VRAM, from position 0 on
    var memory: List[Here]
    var about: List[Memory]
    var window: Int
    var limit: Int  # bytes of RAM; 0 keeps nothing
    var near: List[Int]  # the layers with a window (or a memory of fixed size, then `window` is 0)
    var far: List[Int]
    var fixed: Bool
    var tail: Int
    var circle: Int  # positions of the layers with a window
    var near_bytes: Int
    var sparse: Int  # long prompts get a return point every so many reads
    var oldest: Int  # the first position that the layers with a window still have
    var asked: Int  # where the last question ended
    var shared: Int  # where this conversation parts from another one, if that needs a return point; else 0
    var wishes: List[Int]  # positions worth going back to
    var points: List[Point]  # this conversation's return points
    var kept: List[Kept]  # the other conversations, the last used at the end
    var numbers: Int  # return points so far
    var disk_dir: String  # SSD prefix cache folder, "" when disabled
    var disk_next: Int  # next rotating slot on SSD

    def __init__(out self, gpu: DeviceContext[], var memory: List[Here], var about: List[Memory], near: List[Bool], window: Int, limit: Int, var disk_dir: String = ""):
        self.gpu = gpu
        self.held = List[Int]()
        self.memory = memory^
        self.about = about^
        self.window = window
        self.limit = limit
        self.near = List[Int]()
        self.far = List[Int]()
        self.circle = 0
        self.near_bytes = 0
        for l in range(len(near)):
            if near[l]:
                self.near.append(l)
                self.near_bytes += self.about[l].size()
            else:
                self.far.append(l)
        self.fixed = len(self.near) > 0 and self.about[self.near[0]].fixed()
        self.tail = TAIL if self.fixed and limit else 0
        if not self.fixed and len(self.near):
            self.circle = self.about[self.near[0]].positions()
        var window_size = self.near_bytes if self.fixed else self.near_bytes * window // max(self.circle, 1)
        self.sparse = 1 + 32 * window_size // max(limit, 1)
        self.oldest = 0
        self.asked = 0
        self.shared = 0
        self.wishes = List[Int]()
        self.points = List[Point]()
        self.kept = List[Kept]()
        self.numbers = 0
        self.disk_dir = disk_dir^
        self.disk_next = 0
        if self.disk_dir:
            make_dir(self.disk_dir)

    def fingerprint(self) -> Int64:
        """Identifies this model's memory layout (layer count, window, FP8/BF16 width) so stale disk caches are ignored."""
        var h = UInt64(len(self.about)) * 1315423911 ^ UInt64(self.window) * 2654435761 ^ UInt64(Int(self.fixed))
        for m in self.about:
            h = (h * 1099511628211) ^ UInt64(m.size() if m.fixed() else m.row())
        return Int64(h)

    def save_disk(mut self) raises:
        """Persists the current conversation's KV state to SSD so restarts or model switches skip prefill."""
        if not self.disk_dir or len(self.held) < DISK_MIN:
            return
        var n = len(self.held)
        var first = 0 if self.fixed or not len(self.near) else max(n - self.window - SLACK, self.oldest, 0)
        var slot = self.disk_next % DISK_SLOTS
        self.disk_next += 1
        var path = self.disk_dir + "/slot_" + String(slot) + ".kv"
        var tmp = path + ".tmp"
        var w = Writer(tmp)
        var header: List[Int64] = [DISK_MAGIC, self.fingerprint(), Int64(n), Int64(first), Int64(len(self.near))]
        if not w.write(Int(header.unsafe_ptr()), len(header) * 8):
            return
        var toks = List[Int64](capacity=n)
        for t in self.held:
            toks.append(Int64(t))
        if not w.write(Int(toks.unsafe_ptr()), n * 8):
            return
        var max_bytes = 0
        for l in self.far:
            max_bytes = max(max_bytes, 2 * n * self.about[l].row())
        for l in self.near:
            max_bytes = max(max_bytes, self.about[l].size() if self.about[l].fixed() else 2 * (n - first) * self.about[l].row())
        if max_bytes == 0:
            return
        var buf = self.gpu.enqueue_create_host_buffer[DType.uint8](max_bytes)
        for l in self.far:
            var bytes = 2 * n * self.about[l].row()
            self.copy(l, 0, n, buf.create_sub_buffer[DType.uint8](0, bytes))
            self.gpu.synchronize()
            if not w.write(Int(buf.unsafe_ptr()), bytes):
                return
        for l in self.near:
            var bytes = self.about[l].size() if self.about[l].fixed() else 2 * (n - first) * self.about[l].row()
            self.copy(l, first, n, buf.create_sub_buffer[DType.uint8](0, bytes))
            self.gpu.synchronize()
            if not w.write(Int(buf.unsafe_ptr()), bytes):
                return
        _ = w^
        _ = header^
        _ = toks^
        rename_file(tmp, path)

    def try_load_disk(mut self, ids: List[Int], best_so_far: Int) raises -> Int:
        """Checks SSD prefix cache slots for a longer match than `best_so_far`, loading it into VRAM if found."""
        if not self.disk_dir or len(ids) < DISK_MIN or best_so_far >= len(ids) - LEAST:
            return -1
        var fp = self.fingerprint()
        var best_slot = -1
        var best_at = best_so_far
        var best_n = 0
        var best_first = 0
        var best_toks = List[Int]()
        var most = len(ids) - 1
        for slot in range(DISK_SLOTS):
            var path = self.disk_dir + "/slot_" + String(slot) + ".kv"
            try:
                var f = File(path)
                var header = List[Int64](length=5, fill=0)
                if not f.read(Int(header.unsafe_ptr()), 40, 0):
                    continue
                if header[0] != DISK_MAGIC or header[1] != fp or Int(header[4]) != len(self.near):
                    continue
                var saved_n = Int(header[2])
                var first = Int(header[3])
                if saved_n < DISK_MIN or saved_n > most:
                    if self.fixed:
                        continue
                var raw_toks = List[Int64](length=saved_n, fill=0)
                if not f.read(Int(raw_toks.unsafe_ptr()), saved_n * 8, 40):
                    continue
                var toks = List[Int](capacity=saved_n)
                for i in range(saved_n):
                    toks.append(Int(raw_toks[i]))
                var same = min(common(toks, ids), most)
                if self.fixed and same != saved_n:
                    continue
                if not self.fixed and len(self.near) > 0 and first > 0 and same < first + self.window:
                    continue
                if same > best_at and same >= DISK_MIN:
                    best_at = same
                    best_slot = slot
                    best_n = saved_n
                    best_first = first
                    best_toks = toks^
            except:
                continue
        if best_slot < 0:
            return -1
        var path = self.disk_dir + "/slot_" + String(best_slot) + ".kv"
        var f = File(path)
        var offset = 40 + best_n * 8
        var max_bytes = 0
        for l in self.far:
            max_bytes = max(max_bytes, 2 * best_n * self.about[l].row())
        for l in self.near:
            max_bytes = max(max_bytes, self.about[l].size() if self.about[l].fixed() else 2 * (best_n - best_first) * self.about[l].row())
        var buf = self.gpu.enqueue_create_host_buffer[DType.uint8](max_bytes)
        for l in self.far:
            var bytes = 2 * best_n * self.about[l].row()
            if not f.read(Int(buf.unsafe_ptr()), bytes, offset):
                return -1
            offset += bytes
            self.copy(l, 0, best_at, buf.create_sub_buffer[DType.uint8](0, bytes), back=True)
            self.gpu.synchronize()
        var first = 0 if self.fixed or not len(self.near) else max(best_at - self.window, 0)
        for l in self.near:
            var bytes = self.about[l].size() if self.about[l].fixed() else 2 * (best_n - best_first) * self.about[l].row()
            if not f.read(Int(buf.unsafe_ptr()), bytes, offset):
                return -1
            offset += bytes
            self.copy(l, first, best_at, buf.create_sub_buffer[DType.uint8](0, bytes), first - best_first, back=True)
            self.gpu.synchronize()
        self.held = List[Int](best_toks[:best_at])
        self.points.clear()
        self.wishes.clear()
        self.oldest = first
        self.shared = 0
        self.asked = len(ids)
        return best_at

    # Between VRAM and RAM

    def copy(self, l: Int, first: Int, end: Int, host: There, skip: Int = 0, back: Bool = False) raises:
        """Layer l's positions from `first` to `end`, to or from `host`'s positions from `skip` on."""
        if self.about[l].fixed():
            if back:
                self.memory[l].enqueue_copy_from(host)
            else:
                host.enqueue_copy_from(self.memory[l])
            return
        var row = self.about[l].row()
        var positions = self.about[l].positions()
        var there = len(host) // (2 * row)
        var now = first
        while now < end:
            var at = now % positions
            var n = min(end - now, positions - at)
            for i in range(2):  # keys, values
                var a = self.memory[l].create_sub_buffer[DType.uint8]((i * positions + at) * row, n * row)
                var b = host.create_sub_buffer[DType.uint8]((i * there + skip + now - first) * row, n * row)
                if back:
                    a.enqueue_copy_from(b)
                else:
                    b.enqueue_copy_from(a)
            now += n

    def save(mut self, layers: List[Int], first: Int, end: Int) raises -> List[There]:
        """New buffers in RAM with these layers' positions. Makes room first."""
        var sizes = List[Int]()
        var all = 0
        for l in layers:
            sizes.append(self.about[l].size() if self.about[l].fixed() else 2 * (end - first) * self.about[l].row())
            all += sizes[len(sizes) - 1]
        self.make_room(all)
        var out = List[There]()
        for i in range(len(layers)):
            out.append(self.gpu.enqueue_create_host_buffer[DType.uint8](sizes[i]))
            self.copy(layers[i], first, end, out[i])
        return out^

    def used(self) -> Int:
        """Bytes in RAM. Return points that several conversations share count once."""
        var out = 0
        var seen = Set[Int]()
        for k in self.kept:
            out += size(k.saved)
            for p in k.points:
                if p.number not in seen:
                    seen.add(p.number)
                    out += size(p.saved)
        for p in self.points:
            if p.number not in seen:
                seen.add(p.number)
                out += size(p.saved)
        return out

    def make_room(mut self, new: Int) raises:
        """Forgets the conversations used longest ago, then return points that lie close together, until `new` bytes fit."""
        if self.used() + new <= self.limit:
            return
        self.gpu.synchronize()  # copies may be under way
        while len(self.kept) and self.used() + new > self.limit:
            _ = self.kept.pop(0)
        while len(self.points) > 1 and self.used() + new > self.limit:
            var closest = 0
            var least = Int.max
            for i in range(len(self.points)):  # without this one, how far apart are its neighbours?
                var before = self.points[i - 1].end if i else 0
                var after = self.points[min(i + 1, len(self.points) - 1)].end
                if after - before < least:
                    closest = i
                    least = after - before
            _ = self.points.pop(closest)

    def forget(mut self) raises:
        """Everything but what is in VRAM, which the next step at position 0 overwrites."""
        self.gpu.synchronize()
        self.held.clear()
        self.points.clear()
        self.kept.clear()
        self.wishes.clear()
        self.asked = 0
        self.shared = 0

    # Going back

    def can_return_to(self, position: Int) -> Bool:
        return max(position - self.window, 0) >= self.oldest or not len(self.near)

    def find(self, ids: List[Int]) -> Found:
        """How many tokens at the beginning of `ids` need no reading, and where they are."""
        var best = Found(0, -1, -1)
        var most = len(ids) - 1  # the last token is always read, as it gives the next one
        for i in range(len(self.kept), -1, -1):  # first the one in VRAM, then the others from the last on
            var now = i == len(self.kept)
            var number = -1 if now else i
            var same = min(common(self.held, ids) if now else common(self.kept[i].tokens, ids), most)
            if (now and self.can_return_to(same)) or not len(self.near):
                if same > best.tokens:
                    best = Found(same, number, -1)
            for p in range(len(self.points) if now else len(self.kept[i].points)):
                var at = self.points[p].back_to(same, self.window) if now else self.kept[i].points[p].back_to(same, self.window)
                if at > best.tokens:
                    best = Found(at, number, p)
        return best^

    def recall(mut self, ids: List[Int]) raises -> Int:
        """Brings back what is known of `ids`, and returns how many tokens that is. The next step must start there."""
        var found = self.find(ids)
        var at = found.tokens
        var from_disk = self.try_load_disk(ids, at)
        if from_disk >= 0:
            return from_disk
        var same = common(self.held, ids)
        var known = same
        for k in self.kept:
            known = max(known, common(k.tokens, ids))
        known = min(known, len(ids) - 1)
        var kept = self.kept[found.kept].copy() if found.kept >= 0 else Kept([], [], [])
        var point = Point(0, 0, [], -1)
        if found.point >= 0:
            point = kept.points[found.point].copy() if found.kept >= 0 else self.points[found.point].copy()
        # what a model thought is left out of its next question: such an end is not worth keeping, another conversation is
        if len(self.held) - same >= LEAST and same < self.asked - SLACK:
            self.keep()
        if found.kept >= 0:
            for i in range(len(self.far)):
                self.copy(self.far[i], 0, at, kept.saved[i], back=True)
            self.held = List[Int](kept.tokens[:at])
            self.points = kept.points.copy()
            self.wishes.clear()
            # it is now the last one used
            var rest = List[Kept]()
            for k in self.kept:
                if len(k.tokens) != len(kept.tokens) or common(k.tokens, kept.tokens) != len(k.tokens):
                    rest.append(k.copy())
            rest.append(kept.copy())
            self.kept = rest^
        if found.point >= 0:
            var first = max(at - self.window, 0)
            for i in range(len(self.near)):
                self.copy(self.near[i], first, at, point.saved[i], first - point.first, back=True)
            self.oldest = first
        if self.limit and known >= at + LEAST:
            self.shared = min(known, len(ids) - self.tail)
        else:  # the next question may write the last one's end differently: then a little before that is right
            self.shared = 0 if found.kept >= 0 else min(self.shared, at)
        self.asked = len(ids)
        self.gpu.synchronize()  # `kept` and `point` may be the last to hold what is being copied
        _ = kept^
        _ = point^
        return at

    def keep(mut self) raises:
        """Saves the conversation in VRAM to RAM."""
        var n = len(self.held)
        var far = 0
        for l in self.far:
            far += 2 * self.about[l].row()
        var back = self.asked if self.asked <= n and self.can_return_to(self.asked) else n
        var first = max(back - self.window - SLACK, self.oldest, 0)
        var near = self.near_bytes if self.fixed else (n - first) * self.near_bytes // max(self.circle, 1)
        if n * far + near > self.limit:
            return
        var others = List[Kept]()  # without older states of the same one
        for k in self.kept:
            if common(k.tokens, self.held) < len(k.tokens):
                others.append(k.copy())
        self.kept = others^
        var points = self.points.copy()
        if len(self.near):
            var near_ones = self.near.copy()
            var place = self.shared if self.shared <= n and self.can_return_to(self.shared) else 0
            for p in points:
                if p.back_to(place, self.window) == place:
                    place = 0
            if place and not self.fixed and place < first + self.window:
                var begin = max(place - self.window - SLACK, self.oldest, 0)
                var saved = self.save(near_ones, begin, place)
                self.numbers += 1
                points.append(Point(begin, place, saved^, self.numbers))
            var saved = self.save(near_ones, first, n)
            self.numbers += 1
            points.append(Point(first, n, saved^, self.numbers))
        var far_ones = self.far.copy()
        var saved = self.save(far_ones, 0, n)
        self.kept.append(Kept(self.held.copy(), saved^, points^))

    # While the engine reads and writes

    def wish(mut self, position: Int):
        """`position` is one that a later question may go back to."""
        if position not in self.wishes:
            self.wishes.append(position)

    def overwrite(mut self, start: Int, end: Int) raises:
        """Called before the positions from `start` to `end` are written."""
        if self.fixed and start != 0 and start != self.oldest:
            raise Error("linear attention cannot go on from there")
        if start == 0:
            self.oldest = 0
        if len(self.held) > start:
            self.held.shrink(start)
        var points = List[Point]()
        for p in self.points:
            if start and p.back_to(start, self.window) >= 0:
                points.append(Point(p.first, min(p.end, start), p.saved.copy(), p.number))
        self.points = points^
        var oldest = max(self.oldest, end - self.circle) if len(self.near) else 0
        var wishes = List[Int]()
        sort(self.wishes)
        for p in self.wishes.copy():
            if p > start:
                continue
            if max(p - self.window - SLACK, 0) >= oldest:
                wishes.append(p)
            elif p and self.limit and self.can_return_to(p):
                var first = max(p - self.window - SLACK, self.oldest, 0)
                var near_ones = self.near.copy()
                var saved = self.save(near_ones, first, p)
                self.numbers += 1
                self.points.append(Point(first, p, saved^, self.numbers))
        self.wishes = wishes^
        self.oldest = oldest
