"""Qwen4's table of n-grams: numbers that a token gets beside its word's row, chosen by the last two and the last three tokens. It is larger
than the RAM, so its rows are read from the SSD, several at once."""

from max.algorithm import sync_parallelize

from base.system import File, NUMBER, Room
from runtime.prepared import Pairs
from runtime.weights import unpack

comptime READERS = 8  # threads


struct PairRows(Movable):
    var about: Pairs
    var file: File  # with the table
    var room: Room  # for the rows on their way from it: one for each thread

    def __init__(out self, var about: Pairs, paths: List[String]) raises:
        self.file = File(paths[about.table.file])
        self.room = Room(READERS * about.table.row_bytes())
        self.about = about^

    def rows_of(self, ids: Span[Int, _], held: List[Int], start: Int) -> List[Int]:
        """Which rows these tokens get: for each one, the first half by two tokens and the other half by three."""
        ref p = self.about

        def token(at: Int) {imm} -> Int:
            """The one at this position, or the one that ends a text if there is none."""
            if at >= start:
                return ids[at - start]
            return held[at] if 0 <= at < len(held) else p.end

        var out = List[Int](capacity=len(ids) * len(p.sizes))
        for at in range(start, start + len(ids)):
            var before = token(at - 1)
            var before_that = token(at - 2) if before != p.end else p.end  # nothing is seen beyond an end
            var two = UInt64(token(at)) * UInt64(p.multipliers[0]) ^ UInt64(before) * UInt64(p.multipliers[1])
            var three = two ^ UInt64(before_that) * UInt64(p.multipliers[2])
            for i in range(len(p.sizes)):
                out.append(p.firsts[i] + Int((two if i < len(p.sizes) // 2 else three) % UInt64(p.sizes[i])))
        return out^

    def look_up(self, ids: Span[Int, _], held: List[Int], start: Int, to: Int, step: Int) raises:
        """Writes the numbers of the first token to the address `to`, and each next one's `step` bytes further on. `held`: the tokens before
        position `start`."""
        ref table = self.about.table
        var rows = self.rows_of(ids, held, start)
        var each = len(self.about.sizes)
        var bytes = table.row_bytes()
        var blocks = table.row_blocks()
        var workers = min(READERS, len(rows))
        var wrong = List[String](length=READERS, fill="")
        var wrong_at = wrong.unsafe_ptr()

        def read(worker: Int) {imm}:
            var own = self.room.part(worker * bytes, bytes)
            for i in range(worker, len(rows), workers):
                try:
                    if not self.file.read(own, table.place + rows[i] * bytes):
                        raise Error("cannot read the n-gram table")
                    unpack(table.kind, Int(own.unsafe_ptr()), blocks, to + i // each * step + i % each * table.columns * NUMBER, 1)
                except problem:
                    wrong_at[unsafe_offset=worker] = String(problem)
                    return

        sync_parallelize(read, workers)
        for one in wrong:
            if one:
                raise Error(one)
