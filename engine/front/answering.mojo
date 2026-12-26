"""One answer, a step at a time, so that others can do something between: show it, send it, or look whether it is still wanted."""

from core.engine import Engine, Reading
from text.forms import Form
from core.picking import Logits, Picker
from text.readers import AnswerReader, Piece
from core.json import Value
from text.tokenizer import Tokenizer


comptime NGRAM = 3  # trailing tokens matched in conversation history for speculative draft
comptime VERIFY = 4  # tokens verified in one CUDA Graph replay (1 known + 3 drafted)


def propose(prompt: List[Int], written: List[Int]) -> List[Int]:
    """Finds the most recent 3-gram match in `prompt + written` and proposes `VERIFY` tokens `[last, d1, d2, d3]`."""
    var p = len(prompt)
    var w = len(written)
    var total = p + w
    if total < NGRAM + VERIFY:
        return []

    def at(idx: Int) {imm} -> Int:
        return prompt[idx] if idx < p else written[idx - p]

    var a = at(total - 3)
    var b = at(total - 2)
    var c = at(total - 1)
    # Search backwards so the most recent matching phrase (e.g. edited code) wins
    var limit = max(0, total - 4096)
    for i in range(total - VERIFY - 1, limit + 1, -1):
        if at(i) == c and at(i - 1) == b and at(i - 2) == a:
            return [c, at(i + 1), at(i + 2), at(i + 3)]
    return []


struct Answering(Movable):
    var reading: Reading
    var picker: Picker
    var form: Optional[Form]  # what the answer must look like
    var openings: List[List[Int]]  # the answer must begin with one of these
    var reader: AnswerReader
    var marks: Tuple[Int, Int]  # of a thought and of a call, if they can come before the answer
    var written: List[Int]
    var most: Int  # tokens to write
    var finished: Bool
    var complete: Bool  # the model has said that it is

    def __init__(out self, mut e: Engine, tok: Tokenizer, var ids: List[Int], most: Int, var picker: Picker, tools: Value, var form: Optional[Form], var openings: List[List[Int]]) raises:
        self.picker = picker^
        self.form = form^
        self.openings = openings^
        self.reader = AnswerReader(tok, ids, tools)
        self.marks = tok.instead_of_answer(tools.true())
        self.written = List[Int]()
        self.most = most
        self.finished = False
        self.complete = False
        self.reading = Reading(e, ids^)

    def tokens(self) -> Int:
        """In the conversation before the answer."""
        return len(self.reading.ids)

    def next(mut self, mut e: Engine, tok: Tokenizer) raises -> List[Piece]:
        """Reads some of the conversation, or writes one (or up to VERIFY speculatively) token(s)."""
        var n = len(self.written)
        if n == 0:
            if not self.reading.next(e):
                return []
        else:
            var by_chance = self.picker.chance or Bool(self.form) or len(self.openings) > 0
            var pos = self.tokens() + n - 1
            if not by_chance and e.speculative and n + VERIFY <= self.most and pos + VERIFY < e.length:
                var draft = propose(self.reading.ids, self.written)
                if len(draft) == VERIFY:
                    if e.past.fixed:
                        e.past.snapshot_fixed()
                    e.step(Span(draft), pos, False)
                    var out = List[Piece]()
                    var accepted = 0
                    for k in range(VERIFY):
                        var pred = e.predicted(k)
                        self.written.append(pred)
                        accepted += 1
                        for piece in self.reader.add(tok, pred):
                            out.append(piece.copy())
                        self.complete = tok.is_end(pred)
                        self.finished = self.complete or len(self.written) >= self.most or pos + accepted >= e.length
                        if self.finished or k + 1 == VERIFY or pred != draft[k + 1]:
                            break
                    if accepted < VERIFY:
                        if e.past.fixed:
                            e.past.restore_fixed()
                            if not self.finished:
                                e.step(Span(draft)[0:accepted], pos, False)
                        elif len(e.past.held) > pos + accepted:
                            e.past.held.shrink(pos + accepted)
                    return out^
            e.step([self.written[n - 1]], pos, by_chance)
        var token = self.pick(e, tok)
        self.written.append(token)
        self.complete = tok.is_end(token)
        self.finished = self.complete or n + 1 >= self.most or self.tokens() + n >= e.length
        return self.reader.add(tok, token)

    def rest(mut self, tok: Tokenizer) raises -> List[Piece]:
        """What was held back until the end."""
        return self.reader.end(tok)

    def pick(mut self, mut e: Engine, tok: Tokenizer) raises -> Int:
        var logits = Logits(unsafe_ptr=Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(e.logits.unsafe_ptr())), length=e.about.vocab)
        if len(self.openings):
            var n = len(self.written)
            var best = -1
            var over = False
            for o in self.openings:
                var same = len(o) >= n
                for i in range(min(n, len(o))):
                    same = same and o[i] == self.written[i]
                if same and len(o) == n:
                    over = True
                elif same and (best < 0 or logits[o[n]] > logits[best]):
                    best = o[n]
            if best >= 0 and not over:
                return best
        if self.form:
            return self.form.value().pick(logits, tok, self.reader, self.marks, self.picker)
        return self.picker.pick(logits) if self.picker.chance else e.likeliest()
