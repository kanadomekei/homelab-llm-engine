"""Ends a thought that has become too long, so that there is an answer.

Some models think until there is no room left for what they were asked. At the limit a few words of ours go on with the thought, then the
marks that end it. The model takes them for its own, and writes the answer from what it has thought so far.
"""

from text.readers import AnswerReader
from text.tokenizer import Tokenizer

comptime ENOUGH = "\n\nI have thought enough. Now I write the answer.\n"


struct ThoughtLimit(Movable):
    var most: Int  # tokens of thoughts in one answer, -1 for any number
    var thought: Int
    var times: Int  # that a thought was ended: some models begin another one
    var ours: List[Int]  # tokens still to be written, whatever the model would rather say

    def __init__(out self, most: Int):
        self.most = most
        self.thought = 0
        self.times = 0
        self.ours = List[Int]()

    def note(mut self, tok: Tokenizer, reader: AnswerReader):
        """After every token of the answer, once `reader` has it."""
        if self.most < 0 or not reader.thinking():
            return
        self.thought += 1
        if self.thought < self.most or len(self.ours) or len(reader.bytes):  # not in the middle of a letter
            return
        # a message with a header says in it whether it is a call, so the model must write that itself; but not another thought
        var free = reader.can_call and self.times == 0
        var end = tok.family.end_thought[1] if free else tok.family.end_thought[0]
        self.ours = tok.encode((String(ENOUGH) if self.times == 0 else String()) + end)
        self.times += 1

    def next(mut self) -> Int:
        """The token that must come now, or -1."""
        return self.ours.pop(0) if len(self.ours) else -1
