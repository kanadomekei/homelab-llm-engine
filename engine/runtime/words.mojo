"""What a token is before the first layer: its row of the word table, which stays in RAM, and for Qwen4 rows of an n-gram table on disk."""

from max.algorithm import sync_parallelize

from base.system import File, NUMBER, Room
from runtime.prepared import Pairs, Prepared, Tensor
from runtime.weights import unpack

comptime READERS = 8  # threads that read n-gram rows from disk in parallel


struct Words(Movable):
    var table: Tensor
    var scale: Float32
    var rows: Room
    var dim: Int
    var width: Int  # numbers for each token
    var pairs: Optional[Pairs]
    var file: Optional[File]  # with the pairs' table
    var room: Room  # for the rows on their way from it

    def __init__(out self, about: Prepared) raises:
        self.table = about.words.copy()
        self.scale = about.words_scale
        self.dim = about.dim
        self.width = about.row_width()
        var bytes = self.table.rows * self.table.row_bytes()
        self.rows = Room(bytes)
        if not File(about.paths[self.table.file]).read(self.rows.address, bytes, self.table.place):
            raise Error("cannot read the word table")
        self.pairs = about.pairs.copy()
        if self.pairs:
            ref table = self.pairs.value().table
            self.file = File(about.paths[table.file])
            self.room = Room(READERS * table.row_bytes())
        else:
            self.file = None
            self.room = Room(0)

    def look_up(self, ids: Span[Int, _], held: List[Int], start: Int, to: Int) raises:
        """Writes the rows of these tokens to the address `to`. `held`: the tokens before position `start`."""
        for i in range(len(ids)):
            unpack(self.table.kind, self.rows.address + ids[i] * self.table.row_bytes(), self.table.row_blocks(), to + i * self.width * NUMBER, self.scale)
        if self.pairs:
            look_up_pairs(self.pairs.value(), self.file.value(), self.room.address, ids, held, start, to, self.width, self.dim)


def look_up_pairs(
    p: Pairs,
    pf: File,
    room_base: Int,
    ids: Span[Int, _],
    held: List[Int],
    start: Int,
    base: Int,
    width: Int,
    dim: Int,
) raises:
    """Reads Qwen4's n-gram table rows for `ids` from SSD in parallel and unpacks them beside the word embeddings."""
    var row_bytes = p.table.row_bytes()
    var row_blocks = p.table.row_blocks()
    var heads = len(p.sizes)
    var half = heads // 2
    var m0 = UInt64(p.multipliers[0])
    var m1 = UInt64(p.multipliers[1])
    var m2 = UInt64(p.multipliers[2])
    var n_ids = len(ids)
    var total = n_ids * heads
    var row_ids = List[Int](capacity=total)
    for i in range(n_ids):
        var now0 = ids[i]
        var now1 = p.end
        var now2 = p.end
        var prev1 = ids[i - 1] if i >= 1 else (held[start + i - 1] if start + i >= 1 and start + i - 1 < len(held) else p.end)
        if prev1 != p.end:
            now1 = prev1
            var prev2 = ids[i - 2] if i >= 2 else (held[start + i - 2] if start + i >= 2 and start + i - 2 < len(held) else p.end)
            if prev2 != p.end:
                now2 = prev2
        var two = UInt64(now0) * m0 ^ UInt64(now1) * m1
        var three = two ^ UInt64(now2) * m2
        for h in range(heads):
            row_ids.append(p.firsts[h] + Int((two if h < half else three) % UInt64(p.sizes[h])))
    var bad = List[Int](length=READERS, fill=0)
    var bad_at = Int(bad.unsafe_ptr())
    var row_ids_at = Int(row_ids.unsafe_ptr())
    var table_place = p.table.place
    var table_kind = p.table.kind
    var table_cols = p.table.columns
    var workers = min(READERS, total)

    def read_pairs(worker: Int) {imm}:
        var buf = room_base + worker * row_bytes
        var rptr = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=row_ids_at)
        for job in range(worker, total, workers):
            var i = job // heads
            var h = job % heads
            var row = rptr[unsafe_offset=job]
            if not pf.read(buf, row_bytes, table_place + row * row_bytes):
                Pointer[Int, MutUntrackedOrigin](unsafe_from_address=bad_at)[unsafe_offset=worker] = 1
                return
            var dst = base + (i * width + dim + h * table_cols) * NUMBER
            unpack(table_kind, buf, row_blocks, dst, Float32(1))

    sync_parallelize(read_pairs, workers)
    _ = row_ids^
    for b in bad:
        if b:
            raise Error("cannot read the n-gram table")
