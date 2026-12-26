"""Parallel file loaders for MoE expert weights and Qwen4's on-disk n-gram (`Pairs`) table."""

from max.algorithm import sync_parallelize
from max.gpu.host import HostBuffer

from runtime.model import Model, NUMBER, Pairs
from base.system import File, Room
from runtime.weights import block, pack, unpack

comptime READERS = 4  # threads that read experts from the file
comptime PAIRS_READERS = 8  # threads that read n-gram rows from disk in parallel


def read_experts(about: Model, experts: List[HostBuffer[DType.uint8]]) raises:
    """All experts from the model's file(s), packed into the form that the GPU operations read."""
    var files = List[File]()
    for p in about.paths:
        files.append(File(p, direct=True))
    var bad = List[Int](length=READERS, fill=0)
    var bad_at = Int(bad.unsafe_ptr())
    var jobs = len(about.expert_files) * 2 * about.experts

    def read_some(worker: Int) {imm}:
        try:
            var largest = 0
            for parts in about.expert_files[0]:
                for t in parts:
                    largest = max(largest, t.rows // about.experts * t.row_bytes())
            var room = Room(largest)
            for job in range(worker, jobs, READERS):
                var e = job % about.experts
                var part = job // about.experts % 2
                var l = job // about.experts // 2
                ref parts = about.expert_files[l][part]
                var all = 0
                for t in parts:
                    all += t.rows // about.experts * t.row_blocks()
                var first = 0
                for t in parts:
                    var blocks = t.rows // about.experts * t.row_blocks()
                    var n = blocks * block(t.kind)[1]
                    var raw = files[t.file].read_near(room.address, n, t.place + e * n)
                    if not raw or not pack(t.kind, raw, blocks, Int(experts[2 * l + part].unsafe_ptr()) + e * about.expert_bytes(part), first, all):
                        Pointer[Int, MutUntrackedOrigin](unsafe_from_address=bad_at)[unsafe_offset=worker] = 1
                        return
                    first += blocks
            _ = room^
        except:
            Pointer[Int, MutUntrackedOrigin](unsafe_from_address=bad_at)[unsafe_offset=worker] = 1

    sync_parallelize(read_some, READERS)
    for b in bad:
        if b:
            raise Error("cannot read the experts from ", about.paths[0])
    _ = files^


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
    var bad = List[Int](length=PAIRS_READERS, fill=0)
    var bad_at = Int(bad.unsafe_ptr())
    var row_ids_at = Int(row_ids.unsafe_ptr())
    var table_place = p.table.place
    var table_kind = p.table.kind
    var table_cols = p.table.columns
    var workers = min(PAIRS_READERS, total)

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
