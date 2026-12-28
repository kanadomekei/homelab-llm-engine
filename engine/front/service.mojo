"""Answers questions that come in through a pipe. The CLI (cli/src/) starts the engine and has the other end of the pipe: it knows what
programs and people want, and the engine knows the model.

One line is one message. In:

    ask NUMBER {...}             a question; the CLI chooses the number
    stop NUMBER                  its answer is long enough
    leave NUMBER                 nobody waits for its answer any more
    (the end)                    the engine puts its conversations away and ends

Out:

    ready {...}                  once, when the first question can come: "length", the tokens that a conversation can have
    NUMBER begin {}              its turn has come
    NUMBER thinking "..."        what is written, bit by bit
    NUMBER answer "..."
    NUMBER call "..."            the name of a tool
    NUMBER arguments "..."       of the last call; all of them together are one JSON object
    NUMBER end {...}             the answer is over. "complete": whether the model has said so. The rest are numbers about it
    NUMBER failed {...}          there is no answer, or no more of it: "status" as in HTTP, "code" and "message"

A question has

    prompt                       the whole conversation, as the text that the model has learned to go on with
    plain                        places in it, as bytes, where no mark begins though its name stands there: somebody has only written it
    least                        tokens that there must be room for after it; else it fails with the code "context_length_exceeded"
    tools, begin                 the tools' descriptions, and the names of those of which the answer must call one; or null
    form                         null, or what the answer must look like: {} for any JSON object, or with a "schema"
    most                         tokens to write, or null
    thought                      tokens to think before the engine ends the thought and lets the model answer, or null for no limit. It is
                                 never more than three quarters of what can be written
    temperature, top_k, top_p, min_p, seed     or null for what the model's makers say

Questions wait for each other. There is one thread: it looks between two tokens whether something has come, which takes far less than a token.
Examples of all these lines are in format/lines.txt. What others print goes to the second output, so that nothing gets between these lines.
"""

from std.ffi import external_call

from base.json import *
from base.system import seconds, tenths
from front.answering import Answering
from front.question import Question, Refusal
from runtime.engine import Engine
from runtime.experts import Counters
from text.forms import Form
from text.pieces import Piece
from text.tokenizer import Tokenizer

comptime CAN_READ = 1  # POLLIN
comptime QUIET = 60.0  # seconds without a question, after which conversations are saved
comptime SELDOM = 300.0  # and between two such times: a long one has hundreds of MB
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
        self.send(number, "failed", failure(status, why, code))


def message(number: String, kind: String, content: Value) -> String:
    return String(number, " ", kind, " ", content.json(), "\n")


def failure(status: Int, why: String, code: String) -> Value:
    var out = new_object()
    out.put("status", status)
    out.put("code", code)
    out.put("message", why)
    return out^


def ending(complete: Bool, prompt: Int, reused: Int, written: Int, reading_ms: Float64, token_ms: Float64, used: Counters) -> Value:
    """How an answer went. `used`: the experts since its first token."""
    var out = new_object()
    out.put("complete", Value.of(complete))
    out.put("prompt", prompt)
    out.put("reused", reused)
    out.put("written", written)
    out.put("reading_ms", Value.real(tenths(reading_ms)))
    out.put("token_ms", Value.real(tenths(token_ms)))
    out.put("experts", used.needed)
    out.put("copied", used.copied)  # fetched from RAM
    return out^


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
        self.pipe.send(job.number, "begin", new_object())
        var form = Form(q.form.value()) if q.form else Optional[Form]()
        var a = Answering(e, tok, q.ids.copy(), q.most, q.picker(), q.tools, form^, q.openings.copy(), q.thought)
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
        if a.stuck:  # only this question's fault: the engine goes on with the others
            print("a question failed:", a.stuck, flush=True)
            self.pipe.fail(job.number, 500, String("the answer could not go on: ", a.stuck))
            return
        var read = a.reading_ms()
        var each = a.token_ms()
        if not self.left:
            send(a.rest(tok))
            var after = e.counters()
            var used = Counters(after.needed - before.needed, after.copied - before.copied)
            self.pipe.send(job.number, "end", ending(a.complete, a.tokens(), a.reading.reused, len(a.written), read, each, used))
        var new = a.tokens() - a.reading.reused
        print(t"{a.tokens()} tokens, {new} new ones read in {tenths(read)} ms; {len(a.written)} written, {tenths(each)} ms each", "; the client left" if self.left else "", sep="", flush=True)


def save_one(mut e: Engine) -> Bool:
    """Puts one more conversation on the SSD, so that little is lost if the PC or the engine stops all of a sudden. Whether there may be
    others."""
    try:
        return e.past.store(1) > 0
    except problem:
        print("a conversation could not be saved:", problem, flush=True)
        return False


def serve(mut e: Engine, tok: Tokenizer) raises:
    var s = Service(e.length)
    var about = new_object()
    about.put("length", e.length)
    s.pipe.send(String("ready ", about.json(), "\n"))
    var unsaved = False
    var saving = False  # one after the other, so that a question need not wait for all
    var saved_at = -SELDOM
    while not s.pipe.over:
        var patience = -1
        if len(s.queue) or saving:
            patience = 0
        elif unsaved:
            patience = Int(max(QUIET, saved_at + SELDOM - seconds()) * 1000)
        s.look(tok, patience)
        if len(s.queue) == 0:
            if unsaved and not s.pipe.over:
                saving = save_one(e)
                unsaved = saving
                saved_at = seconds()
            continue
        unsaved = True
        saving = False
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
