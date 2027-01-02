"""One answer, a step at a time, so that others can do something between: show it, send it, or look whether it is still wanted."""

from base.json import Value
from base.system import seconds
from front.drafts import Drafts
from runtime.engine import Engine
from runtime.reading import Reading
from runtime.runner import TRIED
from text.calls import CallForm
from text.forms import NOWHERE, TextForm
from text.limit import ThoughtLimit
from text.picking import NO_TOKEN_FITS, Picker
from text.readers import AnswerReader, Piece
from text.tokenizer import Tokenizer


struct Answering(Movable):
    var reading: Reading
    var picker: Picker
    var form: Optional[TextForm]  # what the answer must look like
    var calls: Optional[CallForm]  # and what its calls must look like, if there are tools
    var openings: List[List[Int]]  # the answer must begin with one of these
    var reader: AnswerReader
    var limit: ThoughtLimit
    var marks: Tuple[Int, Int]  # of a thought and of a call, if they can come before the answer
    var drafts: Drafts
    var written: List[Int]
    var most: Int  # tokens to write
    var finished: Bool
    var complete: Bool  # the model has said that it is
    var stuck: String  # why it could not go on, though the engine is all right; "" if it could
    var began: Float64
    var first: Float64  # when the first token was there
    var paused: Float64  # when it was put away, or 0

    def __init__(
        out self,
        mut e: Engine,
        tok: Tokenizer,
        var ids: List[Int],
        most: Int,
        var picker: Picker,
        var form: Optional[TextForm] = None,
        var reader: Optional[AnswerReader] = None,
        var calls: Optional[CallForm] = None,
        var openings: List[List[Int]] = [],
        thought: Int = -1,
    ) raises:
        """`reader` and `calls`: see `Question`; None without tools. `thought`: tokens to think at most, -1 for any number."""
        self.began = seconds()
        self.first = self.began
        self.paused = 0
        self.picker = picker^
        self.form = form^
        self.openings = openings^
        if reader:
            self.reader = reader.take()
        else:
            self.reader = AnswerReader(tok, ids, Value())
            self.reader.can_call = False
        self.calls = calls^
        self.limit = ThoughtLimit(thought)
        self.marks = tok.instead_of_answer(Bool(self.calls))
        self.drafts = Drafts(e.draft_cost())
        self.written = List[Int]()
        self.most = most
        self.finished = False
        self.complete = False
        self.stuck = ""
        self.reading = Reading(e, ids^)

    def tokens(self) -> Int:
        """In the conversation before the answer."""
        return len(self.reading.ids)

    def next(mut self, mut e: Engine, tok: Tokenizer) raises -> List[Piece]:
        """Reads some of the conversation, or writes a token, or several if a draft was right."""
        var n = len(self.written)
        if n == 0:
            if not self.reading.next(e):
                return []
            var out = self.write(tok, self.pick(tok, e.runner.last_logits(), e.runner.likeliest()), e.length)
            self.first = seconds()
            return out^
        var logits = self.picker.chance or Bool(self.form) or Bool(self.calls) or len(self.openings) > 0 or self.has_thought_enough()
        var at = self.tokens() + n - 1  # of the last token, which has not been read yet
        if e.drafts and n + TRIED <= self.most and at + TRIED < e.length:
            var draft = self.drafts.next(self.reading.ids, self.written)
            if len(draft):
                return self.try_out(e, tok, draft, at, logits)
        e.step([self.written[n - 1]], at, logits)
        var token = self.pick(tok, e.runner.last_logits(), e.runner.likeliest())
        self.drafts.compare(token)
        return self.write(tok, token, e.length)

    def try_out(mut self, mut e: Engine, tok: Tokenizer, draft: List[Int], at: Int, logits: Bool) raises -> List[Piece]:
        """Every token is picked as if it had come alone. While that gives the draft's next token, the numbers for the one after it are
        right too."""
        var out = List[Piece]()
        e.try_out(draft, at, logits)
        var right = 0
        while right < len(draft):
            var token = self.pick(tok, e.runner.logits_after(right), e.runner.predicted(right))
            out.extend(self.write(tok, token, e.length))
            right += 1
            if self.finished or (right < len(draft) and token != draft[right]):
                break
        self.drafts.note(right)
        if right < len(draft):
            e.take_back(draft, at, right, go_on=not self.finished)
        return out^

    def write(mut self, tok: Tokenizer, token: Int, length: Int) raises -> List[Piece]:
        self.written.append(token)
        self.complete = tok.is_end(token)
        self.finished = self.complete or len(self.written) >= self.most or self.tokens() + len(self.written) > length
        var out = self.reader.add(tok, token)
        self.limit.note(tok, self.reader)
        if self.calls:
            self.calls.value().note(tok, self.reader, token)
        return out^

    def rest(mut self, tok: Tokenizer) raises -> List[Piece]:
        """What was held back until the end."""
        return self.reader.end(tok)

    def has_thought_enough(self) -> Bool:
        """Whether no other thought may begin. One more after the limit is ended at once, and some models find their way to a call from there;
        but others begin one after the other, for ever. In a family with headers the engine writes the next one itself."""
        return self.limit.times > 1 and not self.reader.family.headers

    def pick[o: MutOrigin](mut self, tok: Tokenizer, logits: Span[Float32, o], likeliest: Int) raises -> Int:
        """The next token. `logits` are those after the last one, if `next` has asked for them, and may be changed; `likeliest` is always there."""
        var ours = self.limit.next()
        if ours >= 0:
            return ours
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
        if self.calls and self.calls.value().state != NOWHERE:
            var first = self.picker.pick(logits) if self.picker.chance else likeliest
            return self.calls.value().pick(logits, tok, self.reader, self.picker, first)
        var marks = self.marks
        var enough = self.has_thought_enough()
        if enough:
            logits[self.reader.open] = Float32.min
            marks[0] = -1
        if self.form:
            var token = self.form.value().pick(logits, tok, self.reader, marks, self.picker)
            if token == NO_TOKEN_FITS:  # the next question may do better. If the model itself is broken, `pick` raises
                self.stuck = "no token fits the form"
                return tok.ends[0]
            return token
        return self.picker.pick(logits) if self.picker.chance or enough else likeliest

    # Taking turns with another answer

    def pause(mut self, mut e: Engine, other: Int) raises -> Bool:
        """Makes room for another conversation, if there is RAM for both. `other`: see `Conversations.pause`."""
        if not e.past.pause(other):
            return False
        self.paused = seconds()
        return True

    def resume(mut self, mut e: Engine) raises:
        """Goes on where it was. The time between does not count."""
        if len(self.written) == 0:
            self.reading.resume(e)
        else:
            var all = self.reading.ids.copy()
            all.extend(Span(self.written))
            var at = e.past.resume(all, asked=self.tokens())
            while at < len(all) - 1:  # what had to be forgotten meanwhile. The last token is read by the next step
                var end = min(at + e.about.chunk, len(all) - 1)
                e.step(Span(all)[at:end], at, False)
                at = end
        var away = seconds() - self.paused
        self.began += away
        self.first += away
        self.paused = 0

    # How long it took

    def reading_ms(self) -> Float64:
        """Until the first token was there."""
        return (self.first - self.began) * 1e3

    def token_ms(self) -> Float64:
        """For each token after the first one, so far."""
        return (seconds() - self.first) * 1e3 / Float64(max(len(self.written) - 1, 1))
