"""One answer, a step at a time, so that others can do something between: show it, send it, or look whether it is still wanted."""

from engine import Engine, Reading
from forms import Form
from picking import Logits, Picker
from readers import AnswerReader, Piece
from json import Value
from tokenizer import Tokenizer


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
        """Reads some of the conversation, or writes a token. Returns what is new of the answer."""
        var n = len(self.written)
        if n == 0:
            if not self.reading.next(e):
                return []
        else:
            var by_chance = self.picker.chance or Bool(self.form) or len(self.openings) > 0
            e.step([self.written[n - 1]], self.tokens() + n - 1, by_chance)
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
