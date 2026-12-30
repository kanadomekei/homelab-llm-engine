"""Reads a conversation, as far as it is new, and leaves return points where a later one may go on (memory/conversations.mojo)."""

from runtime.engine import Engine


struct Reading(Movable):
    """Reads what is new in a conversation, piece by piece, so that others can do something between."""

    var ids: List[Int]
    var reused: Int  # tokens at the beginning that were still in memory
    var begun: Int  # and when it was last taken up
    var at: Int  # the next one to read
    var pieces: Int

    def __init__(out self, mut e: Engine, var ids: List[Int]) raises:
        if len(ids) == 0 or len(ids) > e.length:
            raise Error("a conversation of ", len(ids), " tokens cannot be read")
        self.reused = e.past.recall(ids)
        self.begun = self.reused
        self.at = self.reused
        self.pieces = 0
        self.ids = ids^

    def next(mut self, mut e: Engine) raises -> Bool:
        """Reads up to a chunk; whether that was the last one."""
        var n = len(self.ids)
        var end = e.past.piece(self.at, self.begun, n, e.about.chunk, self.pieces)
        e.step(Span(self.ids)[self.at : end], self.at)
        self.at = end
        self.pieces += 1
        e.past.piece_read(end, self.begun, n)
        return end == n

    def resume(mut self, mut e: Engine) raises:
        """Goes on after `Conversations.pause`."""
        self.begun = e.past.resume(self.ids, asked=len(self.ids))
        self.at = self.begun
        self.pieces = 0
