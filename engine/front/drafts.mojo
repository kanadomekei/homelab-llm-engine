"""Guesses the next tokens of an answer: programs, lists and quotations repeat what was already said.

The last three tokens may have come before. Then what followed them there is a draft, and the engine reads it together with the last
token, which takes little longer than one token alone. As far as the model would have written the same, those steps are saved.
A text that repeats itself less than that pays for is better written token by token. So every draft counts, also those that are only
compared with what is written afterwards, and none is tried while they are wrong too often.
"""

from runtime.engine import TRIED

comptime LAST = 3  # tokens that must have come before in the same order
comptime BACK = 4096  # and not longer ago than this
comptime WEIGHT = 0.15  # of the newest draft in the average


struct Drafts(Movable):
    var worth: Float64  # how many tokens a draft must bring on average
    var brings: Float64  # and how many the last ones have brought or would have, the one that is certain among them
    var watched: List[Int]  # a draft that was not tried: what should come next
    var right: Int  # and how much of it has come

    def __init__(out self, worth: Float64):
        self.worth = worth
        self.brings = worth  # the first one is tried
        self.watched = List[Int]()
        self.right = 0

    def next(mut self, prompt: List[Int], written: List[Int]) -> List[Int]:
        """The last token and those that may follow it, or nothing if that is not worth trying."""
        var found = List[Int]() if len(self.watched) else repeated(prompt, written)
        if not len(found) or self.brings >= self.worth:
            return found^
        self.watched = List[Int](Span(found)[1:])
        self.right = 0
        return []

    def note(mut self, brought: Int):
        """A draft has brought so many tokens."""
        self.brings += WEIGHT * (Float64(brought) - self.brings)

    def compare(mut self, token: Int):
        """This one was written without a draft."""
        if not len(self.watched):
            return
        var same = token == self.watched[self.right]
        self.right += Int(same)
        if not same or self.right == len(self.watched):
            self.note(min(self.right + 1, TRIED))
            self.watched.clear()


def repeated(prompt: List[Int], written: List[Int]) -> List[Int]:
    """The last token, and what followed the last `LAST` ones when they came before, the most recent time."""
    var p = len(prompt)
    var all = p + len(written)

    def at(i: Int) {imm} -> Int:
        return prompt[i] if i < p else written[i - p]

    for end in range(all - TRIED, max(LAST - 2, all - BACK), -1):  # where the same tokens may have ended
        var same = 0
        while same < LAST and at(end - same) == at(all - 1 - same):
            same += 1
        if same == LAST:
            var out = List[Int]()
            for i in range(TRIED):
                out.append(at(end + i))
            return out^
    return []
