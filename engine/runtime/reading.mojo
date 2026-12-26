"""Reads a conversation, as far as it is new, and leaves return points where a later one may go on (memory/conversations.mojo)."""

from runtime.engine import Engine


struct Reading(Movable):
    """Reads what is new in a conversation, piece by piece, so that others can do something between."""

    var ids: List[Int]
    var reused: Int  # tokens at the beginning that were still in memory
    var at: Int  # the next one to read
    var pieces: Int

    def __init__(out self, mut e: Engine, var ids: List[Int]) raises:
        if len(ids) == 0 or len(ids) > e.length:
            raise Error("a conversation of ", len(ids), " tokens cannot be read")
        self.reused = e.past.recall(ids)
        self.at = self.reused
        self.pieces = 0
        self.ids = ids^

    def next(mut self, mut e: Engine) raises -> Bool:
        """Reads up to a chunk; whether that was the last one."""
        var n = len(self.ids)
        var stop = max(n - e.past.tail, self.reused)  # the last few apart, if the next question may go back to where they begin
        var end = min(self.at + e.about.chunk, n)
        if self.at < stop:
            end = min(end, stop)
        if self.at < e.past.now.shared:
            end = min(end, e.past.now.shared)
        if self.at > self.reused and (self.pieces % e.past.sparse == 0 or self.at == stop):
            e.past.now.wish(self.at)
        e.step(Span(self.ids)[self.at : end], self.at)
        self.at = end
        self.pieces += 1
        if end == n:
            e.past.now.wish(stop)
        if end == e.past.now.shared:
            e.past.now.wish(end)
        return end == n
