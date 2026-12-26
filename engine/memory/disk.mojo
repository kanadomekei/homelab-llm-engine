"""Conversations on the SSD, for the next time the engine starts with this model: up to `SLOTS` files.

They are written when the engine ends, not while somebody waits for an answer. A file holds all that a conversation has in RAM:

    whole numbers of 64 bits     MAGIC, the model, the file's size, when it was written, where the last question ended, how many tokens,
                                 how many return points; then each point's first and last position, and the tokens
    the layers that see everything, one after the other
    each return point's layers

A file that is not whole, or that comes from another preparation of the model, is as good as none.
"""

from std.ffi import external_call

from base.system import File, Writer, make_dir, remove_file, rename_file
from memory.layers import There

comptime MAGIC = 0x3445564153564B  # another number for another form of these files
comptime LEAST_SAVED = 512  # shorter conversations are read again as quickly
comptime SLOTS = 4
comptime NUMBERS = 7  # before the points
comptime OVERLAP = 32  # the next question may write the last one's end differently, so a return point reaches back a little further


def common(a: List[Int], b: List[Int]) -> Int:
    """How many tokens at the beginning are the same."""
    var n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def back_to(first: Int, end: Int, position: Int, window: Int) -> Int:
    """The latest position up to `position` that layers with a window can go on from, if they are known from `first` to `end`; or -1."""
    var at = min(position, end)
    return at if first == 0 or at >= first + window else -1


struct Stored(Copyable, Movable):
    """What the beginning of a file says."""

    var slot: Int
    var written: Int  # seconds since 1970
    var asked: Int
    var firsts: List[Int]  # of the return points
    var ends: List[Int]
    var tokens: List[Int]
    var data: Int  # where the layers begin

    def __init__(out self, slot: Int, var numbers: List[Int64], f: File) raises:
        self.slot = slot
        self.written = Int(numbers[3])
        self.asked = Int(numbers[4])
        var n = Int(numbers[5])
        var points = Int(numbers[6])
        self.data = (NUMBERS + 2 * points + n) * 8
        if n < 0 or points < 0 or Int(numbers[2]) != f.size() or self.data > f.size():
            raise Error("not whole")
        var rest = List[Int64](length=2 * points + n, fill=0)
        if not f.read(Int(rest.unsafe_ptr()), len(rest) * 8, NUMBERS * 8):
            raise Error("cannot be read")
        self.firsts = List[Int]()
        self.ends = List[Int]()
        for i in range(points):
            self.firsts.append(Int(rest[2 * i]))
            self.ends.append(Int(rest[2 * i + 1]))
        self.tokens = List[Int](capacity=n)
        for i in range(2 * points, len(rest)):
            self.tokens.append(Int(rest[i]))


struct Match(Copyable, Movable):
    """How a file helps with a question."""

    var file: Int  # its place in `files`, or -1
    var same: Int  # so many tokens are the same
    var at: Int  # and from here the engine can go on
    var point: Int  # with this return point; -1 if none is needed

    def __init__(out self):
        self.file = -1
        self.same = 0
        self.at = 0
        self.point = -1


struct Disk(Movable):
    var folder: String  # "" for none
    var model: Int  # stands for one preparation of one model
    var files: List[Stored]

    def __init__(out self, var folder: String, model: Int):
        self.folder = folder^
        self.model = model
        self.files = List[Stored]()
        if not self.folder:
            return
        make_dir(self.folder)
        for slot in range(SLOTS):
            try:
                var f = File(self.path(slot))
                var numbers = List[Int64](length=NUMBERS, fill=0)
                if f.read(Int(numbers.unsafe_ptr()), NUMBERS * 8, 0) and Int(numbers[0]) == MAGIC and Int(numbers[1]) == model:
                    self.files.append(Stored(slot, numbers^, f))
            except:
                pass  # there is none, or it is not whole: its slot is free

    def path(self, slot: Int) -> String:
        return String(self.folder, "/", slot, ".conversation")

    def find(self, ids: List[Int], window: Int, needs_points: Bool) -> Match:
        """The file that spares the most reading. Its `same` is the longest beginning that any file shares with `ids`."""
        var best = Match()
        var most = len(ids) - 1
        for i in range(len(self.files)):
            ref file = self.files[i]
            var same = min(common(file.tokens, ids), most)
            best.same = max(best.same, same)
            if not needs_points and same > best.at:
                best.file = i
                best.at = same
            for p in range(len(file.firsts) if needs_points else 0):
                var at = back_to(file.firsts[p], file.ends[p], same, window)
                if at > best.at:
                    best.file = i
                    best.at = at
                    best.point = p
        return best^

    def slot_for(self, tokens: List[Int], taken: List[Int]) -> Tuple[Int, Bool]:
        """Where a conversation belongs, and whether it must be written there: in the place of its own earlier state, in a free one, or in
        that of the one written longest ago."""
        var oldest = -1
        var used = taken.copy()
        for i in range(len(self.files)):
            ref file = self.files[i]
            if file.slot in taken:
                continue
            used.append(file.slot)
            var same = common(file.tokens, tokens)
            if same == len(tokens):
                return (file.slot, False)
            if same >= file.asked - OVERLAP:
                return (file.slot, True)
            if oldest < 0 or file.written < self.files[oldest].written:
                oldest = i
        for slot in range(SLOTS):
            if slot not in used:
                return (slot, True)
        return (self.files[oldest].slot if oldest >= 0 else -1, True)

    def write(self, slot: Int, tokens: List[Int], asked: Int, firsts: List[Int], ends: List[Int], bytes: Int, more: Some[def(mut w: Writer) raises -> None]) raises:
        """`more` writes the layers, `bytes` in all. Until everything is there, the file has another name."""
        var numbers: List[Int64] = [Int64(MAGIC), Int64(self.model), 0, Int64(external_call["time", Int](0)), Int64(asked), Int64(len(tokens)), Int64(len(firsts))]
        for i in range(len(firsts)):
            numbers.append(Int64(firsts[i]))
            numbers.append(Int64(ends[i]))
        for t in tokens:
            numbers.append(Int64(t))
        numbers[2] = Int64(len(numbers) * 8 + bytes)
        var path = self.path(slot)
        try:
            var w = Writer(path + ".new")
            w.write(Int(numbers.unsafe_ptr()), len(numbers) * 8)
            more(w)
            if w.at != Int(numbers[2]):
                raise Error("the file has another size than it should")
            _ = w^
            rename_file(path + ".new", path)
        except problem:
            remove_file(path + ".new")
            raise problem^
        _ = numbers^


def write_all(mut w: Writer, buffers: List[There]) raises:
    for b in buffers:
        w.write(Int(b.unsafe_ptr()), len(b))
