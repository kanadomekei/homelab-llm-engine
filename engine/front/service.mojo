"""Answers questions that come in through a pipe. The CLI (cli/src/) starts the engine and has the other end of the pipe: it knows what
programs and people want, and the engine knows the model.

One line is one message. In:

    ask NUMBER {...}             a question; the CLI chooses the number
    stop NUMBER                  its answer is long enough
    leave NUMBER                 nobody waits for its answer any more
    (the end)                    the engine puts its conversations away and ends

Out:

    ready {...}                  once, when the first question can come: "length", the tokens that a conversation can have, and "thinking",
                                 whether the model can do without it: "free", "always" or "fixed" (it does as it likes)
    NUMBER begin {...}           its turn has come. "forgotten": how many old questions there was no room for
    NUMBER thinking "..."        what is written, bit by bit
    NUMBER answer "..."
    NUMBER call "..."            the name of a tool
    NUMBER arguments "..."       of the last call; all of them together are one JSON object
    NUMBER end {...}             the answer is over. "complete": whether the model has said so. The rest are numbers about it
    NUMBER failed {...}          there is no answer, or no more of it: "status" as in HTTP, "code" and "message"

A question has

    messages                     as `Tokenizer.chat` wants them
    tools, begin                 the tools' descriptions, and the names of those of which the answer must call one; or null
    form                         null, or what the answer must look like: {} for any JSON object, else with "schema", "name", "description"
    effort                       "none", "low", "medium", "high", or "" for what the model likes
    most                         tokens to write, or null
    temperature, top_k, top_p, min_p, seed     or null for what the model's makers say
    forget                       true: if there is no room for all of it, leave out its oldest questions with their answers

Questions wait for each other. There is one thread: it looks between two tokens whether something has come, which takes microseconds.
What others print goes to the second output, so that nothing gets between these lines.
"""

from std.ffi import external_call

from base.json import *
from base.system import tenths
from front.answering import Answering
from front.question import Question, Refusal
from runtime.engine import Engine
from runtime.experts import Counters
from text.forms import Form
from text.pieces import Piece
from text.tokenizer import Tokenizer

comptime CAN_READ = 1  # POLLIN
comptime KINDS = ["thinking", "answer", "call", "arguments"]  # of pieces, by their numbers


struct Pipe(Movable):
    """What the CLI sends, line by line, and what it gets."""

    var to: Int32
    var got: List[UInt8]
    var seen: Int  # bytes of `got` without a line's end
    var over: Bool

    def __init__(out self):
        self.to = external_call["dup", Int32](Int32(1))
        _ = external_call["dup2", Int32](Int32(2), Int32(1))
        self.got = List[UInt8]()
        self.seen = 0
        self.over = False

    def lines(mut self, wait: Int) -> List[String]:
        """What has come. Waits up to `wait` milliseconds for it, or for ever if that is -1."""
        var out = List[String]()
        var some = List[UInt8](length=1 << 16, fill=0)
        var patience = wait
        while not self.over:
            var ask: List[Int32] = [0, CAN_READ]  # struct pollfd
            var n = external_call["poll", Int32](Int(ask.unsafe_ptr()), 1, Int32(patience))
            _ = ask^
            if n <= 0:
                break
            patience = 0
            var more = external_call["__read", Int](Int32(0), Int(some.unsafe_ptr()), len(some))
            if more <= 0:
                self.over = True
                break
            self.got.extend(Span(some)[:more])
            var begin = 0
            for i in range(self.seen, len(self.got)):
                if self.got[i] == 10:
                    out.append(readable(Span(self.got)[begin:i]))
                    begin = i + 1
            if begin:
                var rest = List[UInt8](Span(self.got)[begin:])
                self.got = rest^
            self.seen = len(self.got)
            if len(out) and wait:
                break
        _ = some^
        return out^

    def send(self, text: String):
        var sent = 0
        while sent < text.byte_length():
            var n = external_call["__write", Int](self.to, Int(text.unsafe_ptr()) + sent, text.byte_length() - sent)
            if n <= 0:
                return  # nobody is there any more: `lines` will notice
            sent += n

    def send(self, number: String, kind: String, content: Value):
        self.send(message(number, kind, content))

    def fail(self, number: String, status: Int, why: String, code: String = ""):
        var about = new_object()
        about.put("status", status)
        about.put("code", code)
        about.put("message", why)
        self.send(number, "failed", about)


def message(number: String, kind: String, content: Value) -> String:
    return String(number, " ", kind, " ", content.json(), "\n")


struct Waiting(Movable):
    """A question whose turn has not come yet."""

    var number: String
    var question: Question

    def __init__(out self, var number: String, var question: Question):
        self.number = number^
        self.question = question^


struct Service(Movable):
    var pipe: Pipe
    var queue: List[Waiting]
    var now: String  # the number of the question that is being answered
    var enough: Bool  # its answer can end here
    var left: Bool  # nobody waits for it any more
    var length: Int

    def __init__(out self, length: Int):
        self.pipe = Pipe()
        self.queue = List[Waiting]()
        self.now = ""
        self.enough = False
        self.left = False
        self.length = length

    def look(mut self, tok: Tokenizer, wait: Int):
        """Takes what has come."""
        for line in self.pipe.lines(wait):
            var words = line.split(" ", 2)
            var number = String(words[1]) if len(words) > 1 else String()
            if words[0] == "ask" and len(words) == 3:
                var asked: Value
                try:
                    asked = parse(String(words[2]))
                except problem:
                    self.pipe.fail(number, 400, String("the question cannot be read: ", problem))
                    continue
                try:
                    self.queue.append(Waiting(number, Question(asked, tok, self.length)))
                except refusal:
                    self.pipe.fail(number, 400, refusal.message, refusal.code)
            elif words[0] == "stop":
                self.enough = self.enough or number == self.now
            elif words[0] == "leave":
                self.left = self.left or number == self.now
                for i in range(len(self.queue) - 1, -1, -1):
                    if self.queue[i].number == number:
                        _ = self.queue.pop(i)

    def answer(mut self, mut e: Engine, tok: Tokenizer, job: Waiting) raises:
        ref q = job.question
        var begin = new_object()
        begin.put("forgotten", q.forgotten)
        self.pipe.send(job.number, "begin", begin)
        var form = Form(q.form.value()) if q.form else Optional[Form]()
        var a = Answering(e, tok, q.ids.copy(), q.most, q.picker(), q.tools, form^, q.openings.copy())
        var before = Counters()  # when the first token was there

        def send(pieces: List[Piece]) {imm}:
            var out = String()
            for p in pieces:
                out += message(job.number, materialize[KINDS]()[p.kind], Value.of(p.text))
            if out:
                self.pipe.send(out)

        while not a.finished and not self.enough and not self.left and not self.pipe.over:
            send(a.next(e, tok))
            if len(a.written) == 1:
                before = e.counters()
            self.look(tok, 0)
        var read = a.reading_ms()
        var each = a.token_ms()
        if not self.left:
            send(a.rest(tok))
            var after = e.counters()
            var end = new_object()
            end.put("complete", Value.of(a.complete))
            end.put("prompt", a.tokens())
            end.put("reused", a.reading.reused)
            end.put("written", len(a.written))
            end.put("reading_ms", Value.real(tenths(read)))
            end.put("token_ms", Value.real(tenths(each)))
            end.put("experts", after.needed - before.needed)  # used since the first token
            end.put("copied", after.copied - before.copied)  # and of these, fetched from RAM
            self.pipe.send(job.number, "end", end)
        var new = a.tokens() - a.reading.reused
        print(t"{a.tokens()} tokens, {new} new ones read in {tenths(read)} ms; {len(a.written)} written, {tenths(each)} ms each", "; the client left" if self.left else "", sep="", flush=True)


def thinking(tok: Tokenizer) raises -> String:
    if tok.thinks_the_same("medium", "none"):
        return "fixed"
    return "always" if tok.thinks_the_same("low", "none") else "free"


def serve(mut e: Engine, tok: Tokenizer) raises:
    var s = Service(e.length)
    var about = new_object()
    about.put("length", e.length)
    about.put("thinking", thinking(tok))
    s.pipe.send(String("ready ", about.json(), "\n"))
    while not s.pipe.over:
        s.look(tok, -1 if len(s.queue) == 0 else 0)
        if len(s.queue) == 0:
            continue
        var job = s.queue.pop(0)
        s.now = job.number
        s.enough = False
        s.left = False
        try:
            s.answer(e, tok, job)
        except problem:
            # a new engine is better than one that may stay broken. The CLI starts it
            print("the engine ends, as a question failed:", problem, flush=True)
            s.pipe.fail(job.number, 500, "the engine failed; its output says why")
            e.past.leave()  # unknown what is in VRAM; the conversations in RAM are whole
            return
        s.now = ""
