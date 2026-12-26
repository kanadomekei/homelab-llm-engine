"""Answers questions that come in through a pipe, for the server (server/src/), which does all that has to do with the network.

One line is one message. In:

    ask NUMBER {...}             a question in the form of OpenAI's API; the server chooses the number
    leave NUMBER                 nobody waits for its answer any more
    (the end)                    the engine puts its conversations away and ends

Out:

    ready LENGTH                 once, when the first question can come
    NUMBER whole STATUS {...}    the answer in one piece, or why there is none, with an HTTP status
    NUMBER event {...}           a part of a stream
    NUMBER end                   and its end

Questions wait for each other. There is one thread: it looks between two tokens whether something has come, which takes microseconds.
What others print goes to the second output, so that nothing gets between these lines.
"""

from std.ffi import external_call

from base.json import *
from front.answering import Answering
from front.requests import *
from runtime.engine import Engine, tenths
from text.forms import Form
from text.pieces import ANSWER, CALL, Piece, THINKING
from text.tokenizer import Tokenizer

comptime CAN_READ = 1  # POLLIN


struct Pipe(Movable):
    """What the server sends, line by line, and what it gets."""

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


struct Waiting(Movable):
    """A question whose turn has not come yet."""

    var number: String
    var asked: Asked

    def __init__(out self, var number: String, var asked: Asked):
        self.number = number^
        self.asked = asked^


struct Service(Movable):
    var pipe: Pipe
    var queue: List[Waiting]
    var now: String  # the number of the question that is being answered
    var left: Bool  # whether nobody waits for that any more
    var thoughts: Thoughts
    var name: String
    var length: Int

    def __init__(out self, var name: String, length: Int):
        self.pipe = Pipe()
        self.queue = List[Waiting]()
        self.now = ""
        self.left = False
        self.thoughts = Thoughts()
        self.name = name^
        self.length = length

    def look(mut self, tok: Tokenizer, wait: Int):
        """Takes what has come."""
        for line in self.pipe.lines(wait):
            var words = line.split(" ", 2)
            var number = String(words[1]) if len(words) > 1 else String()
            if words[0] == "ask" and len(words) == 3:
                try:
                    self.queue.append(Waiting(number, Asked(self.body(String(words[2])), tok, self.length, self.thoughts)))
                except problem:
                    self.refuse(number, problem)
            elif words[0] == "leave":
                self.left = self.left or number == self.now
                for i in range(len(self.queue) - 1, -1, -1):
                    if self.queue[i].number == number:
                        _ = self.queue.pop(i)

    def body(self, text: String) raises -> Value:
        var out: Value
        try:
            out = parse(text)
        except:
            raise refused(400, "the request is not JSON")
        if out.kind != OBJECT:
            raise refused(400, "the request must be a JSON object")
        return out^

    def whole(self, number: String, status: Int, content: Value):
        self.pipe.send(String(number, " whole ", status, " ", content.json(), "\n"))

    def refuse(self, number: String, problem: Error):
        var parts = String(problem).split(APART)
        var status = 500
        try:
            status = atol(parts[0]) if len(parts) == 3 else 500
        except:
            pass
        if len(parts) != 3:
            print("a request failed:", problem, flush=True)
        var about = new_object()
        about.put("message", String(parts[2]) if len(parts) == 3 else "the engine failed; its output says why")
        about.put("type", "server_error" if status >= 500 else "invalid_request_error")
        about.put("code", Value.of(String(parts[1])) if len(parts) == 3 and parts[1] else Value())
        var content = new_object()
        content.put("error", about^)
        self.whole(number, status, content)

    def answer(mut self, mut e: Engine, tok: Tokenizer, job: Waiting) raises:
        var asked = job.asked.copy()
        var out = Answer(job.number, self.name, asked)
        if asked.stream:
            self.pipe.send(out.begin())
        var form = Form(asked.form.value()) if asked.form else Optional[Form]()
        var a = Answering(e, tok, asked.ids.copy(), asked.most, asked.picker(), asked.tools, form^, asked.openings.copy())
        while not a.finished and not out.stop.found and not self.left and not self.pipe.over:
            var events = out.add(a.next(e, tok))
            self.look(tok, 0)
            if events:
                self.pipe.send(events)
        if not self.left:
            var events = out.end(a.rest(tok) if not out.stop.found else List[Piece](), a.complete, a.tokens(), len(a.written), a.reading.reused)
            if asked.stream:
                self.pipe.send(events)
            else:
                self.whole(job.number, 200, out.whole())
        if len(out.calls):
            self.thoughts.add(out.calls[0]["id"].text, out.thinking)
        var new = a.tokens() - a.reading.reused
        print(t"{a.tokens()} tokens, {new} new ones read in {tenths(a.reading_ms())} ms; {len(a.written)} written, {tenths(a.token_ms())} ms each", "; the client left" if self.left else "", sep="", flush=True)


struct Answer(Movable):
    """What the client gets, in the form of OpenAI's API."""

    var line: String  # what every line about it begins with
    var about: Value  # what every part of it says
    var stream: Bool
    var count: Bool
    var stop: StopText
    var text: String
    var thinking: String
    var calls: List[Value]
    var reason: String
    var usage: Value

    def __init__(out self, number: String, name: String, asked: Asked):
        self.line = number + " "
        self.about = new_object()
        self.about.put("id", "chatcmpl-" + new_id(32))
        self.about.put("created", external_call["time", Int](0))
        self.about.put("model", name)
        self.stream = asked.stream
        self.count = asked.count
        self.stop = StopText(asked.stops.copy())
        self.text = ""
        self.thinking = ""
        self.calls = List[Value]()
        self.reason = "length"
        self.usage = new_object()

    def event(self, var choice: Optional[Value], usage: Bool = False) -> String:
        var one = self.about.own()
        one.put("object", "chat.completion.chunk")
        var choices = new_list()
        if choice:
            choices.append(choice.value().copy())
        one.put("choices", choices^)
        if usage:
            one.put("usage", self.usage.copy())
        return self.line + "event " + one.json() + "\n"

    def change(self, var delta: Value, reason: String = "") -> String:
        var choice = new_object()
        choice.put("index", 0)
        choice.put("delta", delta^)
        choice.put("finish_reason", Value.of(reason) if reason else Value())
        return self.event(choice^)

    def begin(self) -> String:
        var delta = new_object()
        delta.put("role", "assistant")
        delta.put("content", "")
        return self.change(delta^)

    def add(mut self, pieces: List[Piece], last: Bool = False) raises -> String:
        """Takes what is new. Returns the lines of a stream for it."""
        var out = String()
        for p in pieces:
            if self.stop.found:
                break
            var delta = new_object()
            if p.kind == ANSWER:
                var text = self.stop.add(p.text)
                if not text:
                    continue
                self.text += text
                delta.put("content", text)
            elif p.kind == THINKING:
                self.thinking += p.text
                delta.put("reasoning_content", p.text)
            else:
                var place = new_object()  # of the call in the answer, and what is new of it
                var function = new_object()
                if p.kind == CALL:
                    function.put("name", p.text)
                    function.put("arguments", "")
                    var call = new_object()
                    call.put("id", "call_" + new_id(24))
                    call.put("type", "function")
                    call.put("function", function.own())
                    place.put("index", len(self.calls))
                    place.put("id", call["id"])
                    place.put("type", "function")
                    self.calls.append(call^)
                else:
                    if len(self.calls) == 0:
                        continue
                    var f = self.calls[len(self.calls) - 1]["function"]
                    f.put("arguments", f["arguments"].text + p.text)
                    function.put("arguments", p.text)
                    place.put("index", len(self.calls) - 1)
                place.put("function", function^)
                delta.put("tool_calls", Value.of([place^]))
            if self.stream:
                out += self.change(delta^)
        return out^

    def end(mut self, rest: List[Piece], complete: Bool, prompt: Int, written: Int, reused: Int) raises -> String:
        """Closes the answer. Returns the last lines of a stream."""
        var out = self.add(rest)
        if not self.stop.found:
            var text = self.stop.add("", last=True)
            if text:
                self.text += text
                var delta = new_object()
                delta.put("content", text)
                out += self.change(delta^)
        self.reason = "stop" if complete or self.stop.found else "length"
        if len(self.calls) and self.reason == "stop":
            self.reason = "tool_calls"
        self.usage.put("prompt_tokens", prompt)
        self.usage.put("completion_tokens", written)
        self.usage.put("total_tokens", prompt + written)
        var details = new_object()
        details.put("cached_tokens", reused)
        self.usage.put("prompt_tokens_details", details^)
        out += self.change(new_object(), self.reason)
        if self.count:
            out += self.event(None, usage=True)
        return out + self.line + "end\n"

    def whole(self) -> Value:
        var message = new_object()
        message.put("role", "assistant")
        message.put("content", Value() if not self.text and len(self.calls) else Value.of(self.text))
        if len(self.calls):
            message.put("tool_calls", Value.of(self.calls.copy()))
        if self.thinking:
            message.put("reasoning_content", self.thinking)
        var choice = new_object()
        choice.put("index", 0)
        choice.put("message", message^)
        choice.put("finish_reason", self.reason)
        var out = self.about.own()
        out.put("object", "chat.completion")
        out.put("choices", Value.of([choice^]))
        out.put("usage", self.usage.copy())
        return out^


def serve(mut e: Engine, tok: Tokenizer, var name: String) raises:
    var s = Service(name^, e.length)
    s.pipe.send(String("ready ", e.length, "\n"))
    while not s.pipe.over:
        s.look(tok, -1 if len(s.queue) == 0 else 0)
        if len(s.queue) == 0:
            continue
        var job = s.queue.pop(0)
        s.now = job.number
        s.left = False
        try:
            s.answer(e, tok, job)
        except problem:
            s.refuse(job.number, problem)
            if len(String(problem).split(APART)) != 3:
                # it did not refuse, it broke: a new engine is better than one that may stay broken. The server starts it
                e.past.leave()  # unknown what is in VRAM; the conversations in RAM are whole
                print("the engine ends after this failure", flush=True)
                return
            e.forget()
        s.now = ""
