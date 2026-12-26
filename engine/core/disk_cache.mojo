"""Persists conversation KV prefixes to NVMe SSD so engine restarts or model switches skip prefill.

Uses a fixed set of `DISK_SLOTS` files chosen by hashing the prompt's leading tokens, so distinct
projects/prompts do not overwrite each other across restarts.
"""

from max.gpu.host import DeviceContext

from core.model import Memory
from core.system import File, Writer, make_dir, rename_file

comptime DISK_MAGIC = Int64(0x4B56434143484531)  # "KVCACHE1"
comptime DISK_MIN = 512  # prefixes shorter than this are faster to recompute than to save/load
comptime DISK_SLOTS = 4  # cache files on SSD per model


def prefix_slot(tokens: List[Int]) -> Int:
    """Deterministic slot index from the first 64 tokens so different prompts keep separate files across restarts."""
    var h = UInt64(14695981039346656037)
    var n = min(len(tokens), 64)
    for i in range(n):
        h = (h ^ UInt64(tokens[i])) * 1099511628211
    return Int(h % UInt64(DISK_SLOTS))


def layout_fingerprint(about: List[Memory], window: Int, fixed: Bool) -> Int64:
    """Identifies a model's memory layout (layers, window, FP8/BF16 width) so stale disk caches are ignored."""
    var h = UInt64(len(about)) * 1315423911 ^ UInt64(window) * 2654435761 ^ UInt64(Int(fixed))
    for m in about:
        h = (h * 1099511628211) ^ UInt64(m.size() if m.fixed() else m.row())
    return Int64(h)


def common_prefix(a: List[Int], b: List[Int]) -> Int:
    """How many tokens at the beginning of `a` and `b` are the same."""
    var n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


struct DiskMatch(Movable):
    """A matching prefix found on SSD."""

    var slot: Int
    var at: Int
    var saved_n: Int
    var saved_first: Int
    var tokens: List[Int]

    def __init__(out self, slot: Int, at: Int, saved_n: Int, saved_first: Int, var tokens: List[Int]):
        self.slot = slot
        self.at = at
        self.saved_n = saved_n
        self.saved_first = saved_first
        self.tokens = tokens^


def find_on_disk(
    disk_dir: String,
    fp: Int64,
    near_count: Int,
    window: Int,
    fixed: Bool,
    ids: List[Int],
    best_so_far: Int,
) -> Optional[DiskMatch]:
    """Scans SSD cache headers for a prefix match longer than `best_so_far`."""
    if not disk_dir or len(ids) < DISK_MIN or best_so_far >= len(ids) - 256:
        return None
    var best_slot = -1
    var best_at = best_so_far
    var best_n = 0
    var best_first = 0
    var best_toks = List[Int]()
    var most = len(ids) - 1
    for slot in range(DISK_SLOTS):
        var path = disk_dir + "/slot_" + String(slot) + ".kv"
        try:
            var f = File(path)
            var header = List[Int64](length=5, fill=0)
            if not f.read(Int(header.unsafe_ptr()), 40, 0):
                continue
            if header[0] != DISK_MAGIC or header[1] != fp or Int(header[4]) != near_count:
                continue
            var saved_n = Int(header[2])
            var first = Int(header[3])
            if saved_n < DISK_MIN or (fixed and saved_n > most):
                continue
            var raw_toks = List[Int64](length=saved_n, fill=0)
            if not f.read(Int(raw_toks.unsafe_ptr()), saved_n * 8, 40):
                continue
            var toks = List[Int](capacity=saved_n)
            for i in range(saved_n):
                toks.append(Int(raw_toks[i]))
            var same = min(common_prefix(toks, ids), most)
            if fixed and same != saved_n:
                continue
            if not fixed and near_count > 0 and first > 0 and same < first + window:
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
        return None
    return DiskMatch(best_slot, best_at, best_n, best_first, best_toks^)


def open_disk_dir(path: String):
    """Ensures the SSD cache directory exists."""
    if path:
        make_dir(path)


def disk_slot_path(disk_dir: String, slot: Int) -> String:
    return disk_dir + "/slot_" + String(slot) + ".kv"


def commit_disk_slot(tmp: String, path: String):
    rename_file(tmp, path)
