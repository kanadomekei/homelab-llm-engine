"""Lets programs made for OpenAI's API talk to the engine.

    GET  /v1/models
    POST /v1/chat/completions    text only, one question at a time, in one piece or as a stream

With ENGINE_API_KEY in the environment, every request needs that key. Requests wait for each other. What a conversation has in common
with an earlier one is not read again, as long as the earlier one is still in VRAM or RAM (conversations.mojo).

There is one thread. While it writes an answer, it looks after the other connections between two tokens, which takes microseconds.
"""

from std.ffi import external_call
from std.os import getenv

from front.answering import Answering
from core.engine import Engine, tenths
from text.forms import Form
from core.json import *
from text.readers import ANSWER, CALL, Piece, THINKING
from front.requests import *
from core.system import seconds
from text.tokenizer import Tokenizer

comptime LARGEST = 8 << 20  # bytes of a request
comptime LARGEST_HEAD = 64 << 10
comptime BEHIND = 4 << 20  # bytes a client may leave unread before it is given up
comptime MOST = 100  # clients at a time
comptime PATIENCE = 60.0  # seconds for a client that says nothing

comptime CAN_READ = 1  # POLLIN and POLLOUT
comptime CAN_WRITE = 4

# What a client is doing
comptime TALKING = 0  # sends a request, or may
comptime WAITING = 1  # for its answer
comptime LEAVING = 2  # has got a last answer; what it still sends is not read any more
comptime GONE = 3


struct Client(Movable):
    var socket: Int32
    var state: Int
    var got: List[UInt8]
    var to_send: List[UInt8]
    var sent: Int  # of these
    var since: Float64  # when it last did something
    var told_to_go_on: Bool

    def __init__(out self, socket: Int32):
        self.socket = socket
        self.state = TALKING
        self.got = List[UInt8]()
        self.to_send = List[UInt8]()
        self.sent = 0
        self.since = seconds()
        self.told_to_go_on = False


struct Waiting(Movable):
    """A question whose turn has not come yet."""

    var client: Int32
    var asked: Asked

    def __init__(out self, client: Int32, var asked: Asked):
        self.client = client
        self.asked = asked^


struct Server(Movable):
    var door: Int32
    var clients: List[Client]
    var queue: List[Waiting]
    var thoughts: Thoughts
    var key: String
    var name: String
    var length: Int

    def __init__(out self, var name: String, length: Int, port: Int) raises:
        self.name = name^
        self.length = length
        self.key = getenv("ENGINE_API_KEY")
        self.clients = List[Client]()
        self.queue = List[Waiting]()
        self.thoughts = Thoughts()
        self.door = external_call["socket", Int32](Int32(2), Int32(1 | 0x800), Int32(0))  # IPv4, does not wait
        var yes: List[Int32] = [1]
        _ = external_call["setsockopt", Int32](self.door, Int32(1), Int32(2), Int(yes.unsafe_ptr()), UInt32(4))
        var address: List[UInt8] = [2, 0, UInt8(port >> 8), UInt8(port & 255), 127, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]  # this PC only
        var bad = external_call["bind", Int32](self.door, Int(address.unsafe_ptr()), UInt32(16)) != 0
        if bad or external_call["listen", Int32](self.door, Int32(64)) != 0:
            raise Error("port ", port, " is in use")
        _ = yes^
        _ = address^

    # The connections

    def find(self, socket: Int32) -> Int:
        for i in range(len(self.clients)):
            if self.clients[i].socket == socket and self.clients[i].state != GONE:
                return i
        return -1

    def look(mut self, tok: Tokenizer, wait: Int):
        """Takes what the clients have sent, and sends what they can take. Waits up to `wait` milliseconds for something to do."""
        var ask: List[Int32] = [self.door, CAN_READ]  # struct pollfd: the socket, and what to wait for
        for i in range(len(self.clients)):
            ref c = self.clients[i]
            ask.append(c.socket)
            ask.append(Int32(CAN_READ | (CAN_WRITE if c.sent < len(c.to_send) else 0)))
        var n = external_call["poll", Int32](Int(ask.unsafe_ptr()), len(ask) // 2, Int32(wait))
        if n > 0:
            for i in range(len(self.clients)):
                var happened = Int(ask[2 * i + 3]) >> 16
                if happened & CAN_WRITE:
                    self.push(i)
                if happened & ~CAN_WRITE and self.clients[i].state != GONE:
                    self.pull(i)
                    if self.clients[i].state == TALKING:
                        self.hear(tok, i)
            if Int(ask[1]) >> 16:
                var new = external_call["accept4", Int32](self.door, 0, 0, Int32(0x800))
                if new >= 0 and len(self.clients) < MOST:
                    var at_once: List[Int32] = [1]
                    _ = external_call["setsockopt", Int32](new, Int32(6), Int32(1), Int(at_once.unsafe_ptr()), UInt32(4))
                    _ = at_once^
                    self.clients.append(Client(new))
                elif new >= 0:
                    _ = external_call["close", Int32](new)
        _ = ask^
        var now = seconds()
        for i in range(len(self.clients) - 1, -1, -1):
            ref c = self.clients[i]
            var tired = now - c.since > (2.0 if c.state == LEAVING else Float64(PATIENCE))
            if tired and c.state != WAITING:
                c.state = GONE
            if c.state == GONE:
                _ = external_call["close", Int32](c.socket)
                _ = self.clients.pop(i)

    def pull(mut self, i: Int):
        """Reads what a client has sent."""
        ref c = self.clients[i]
        var some = List[UInt8](length=1 << 16, fill=0)
        while True:
            var n = external_call["recv", Int](c.socket, Int(some.unsafe_ptr()), len(some), Int32(0x40))  # does not wait
            if n > 0:
                c.since = seconds()
                if c.state != LEAVING:
                    c.got.extend(Span(some)[:n])
                if len(c.got) > LARGEST + 2 * LARGEST_HEAD:
                    c.state = GONE
                    break
                if n == len(some):
                    continue
            elif n == 0:
                c.state = GONE  # also when it was waiting: nobody is left to answer
            elif external_call["__errno_location", Pointer[Int32, MutUntrackedOrigin]]()[] != 11:
                c.state = GONE
            break

    def push(mut self, i: Int):
        """Sends as much as a client takes now."""
        ref c = self.clients[i]
        while c.sent < len(c.to_send):
            var n = external_call["send", Int](c.socket, Int(c.to_send.unsafe_ptr()) + c.sent, len(c.to_send) - c.sent, Int32(0x4040))  # does not wait
            if n <= 0:
                if external_call["__errno_location", Pointer[Int32, MutUntrackedOrigin]]()[] != 11 or len(c.to_send) - c.sent > BEHIND:
                    c.state = GONE
                return
            c.sent += n
            c.since = seconds()
        c.to_send.clear()
        c.sent = 0
        if c.state == LEAVING:  # says that nothing more comes, and waits until the client has seen it
            _ = external_call["shutdown", Int32](c.socket, Int32(1))

    def send(mut self, i: Int, text: String):
        self.clients[i].to_send.extend(text.as_bytes())
        self.push(i)

    def reply(mut self, i: Int, status: Int, content: Value, last: Bool = False):
        """A whole answer. `last`: the connection closes after it."""
        var body = content.json()
        var head = String("HTTP/1.1 ", status, " ", word_of(status), "\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: ", body.byte_length(), "\r\n")
        self.clients[i].state = LEAVING if last else TALKING
        self.clients[i].since = seconds()
        self.send(i, head + ("Connection: close\r\n" if last else "") + "\r\n" + body)

    def refuse(mut self, i: Int, problem: Error):
        var parts = String(problem).split(APART)
        var status = 500
        try:
            status = atol(parts[0]) if len(parts) == 3 else 500
        except:
            pass
        var about = new_object()
        about.put("message", String(parts[2]) if len(parts) == 3 else "the engine failed; its output says why")
        about.put("type", "server_error" if status >= 500 else "invalid_request_error")
        about.put("code", Value.of(String(parts[1])) if len(parts) == 3 and parts[1] else Value())
        var content = new_object()
        content.put("error", about^)
        self.reply(i, status, content, last=True)

    # Requests

    def hear(mut self, tok: Tokenizer, i: Int):
        """Answers a request, or puts it into the queue, once all of it is there."""
        var end = -1
        ref got = self.clients[i].got
        for k in range(len(got) - 3):
            if got[k] == 13 and got[k + 1] == 10 and got[k + 2] == 13 and got[k + 3] == 10:
                end = k
                break
        if end < 0:
            if len(got) > LARGEST_HEAD:
                self.refuse(i, refused(431, "the request's head is too long"))
            return
        try:
            var lines = readable(Span(got)[:end]).split("\r\n")
            var first = lines[0].split(" ")
            if len(first) != 3 or not first[2].startswith("HTTP/1."):
                raise refused(400, "this is no HTTP request")
            var last = first[2] == "HTTP/1.0"
            var given = String()
            var type = String()
            var size = -1
            var go_on = False
            for k in range(1, len(lines)):
                var colon = lines[k].find(":")
                if not colon:
                    continue
                var name = text_of(lines[k].as_bytes()[: colon.value()]).lower()
                var value = String(text_of(lines[k].as_bytes()[colon.value() + 1 :]).strip())
                if name == "authorization":
                    given = value
                elif name == "content-type":
                    type = String(value.split(";")[0].strip()).lower()
                elif name == "content-length":
                    try:
                        size = atol(value)
                    except:
                        pass
                elif name == "expect":
                    go_on = value.lower() == "100-continue"
                elif name == "connection":
                    last = last or value.lower() == "close"
            var path = String(first[1])
            if first[0] == "GET":
                if path == "/health":
                    var fine = new_object()
                    fine.put("status", "ok")
                    self.done_with(i, end + 4)
                    return self.reply(i, 200, fine, last)
                self.allow(given)
                if path != "/v1/models":
                    raise refused(404, "there is nothing here")
                self.done_with(i, end + 4)
                return self.reply(i, 200, self.models(), last)
            if first[0] != "POST":
                raise refused(501, "only GET and POST are known here")
            self.allow(given)
            if path != "/v1/chat/completions":
                raise refused(404, "there is nothing here")
            # a web page may send other types to this PC without the browser asking first
            if type != "application/json":
                raise refused(415, "the request must be application/json")
            if size < 0:
                raise refused(411, "the request must say how long it is")
            if size > LARGEST:
                raise refused(413, String("a request can have ", LARGEST, " bytes"))
            if len(got) < end + 4 + size:
                if go_on and not self.clients[i].told_to_go_on:
                    self.clients[i].told_to_go_on = True
                    self.send(i, "HTTP/1.1 100 Continue\r\n\r\n")
                return
            var body: Value
            try:
                body = parse(readable(Span(got)[end + 4 : end + 4 + size]))
            except:
                raise refused(400, "the request is not JSON")
            if body.kind != OBJECT:
                raise refused(400, "the request must be a JSON object")
            var asked = Asked(body, tok, self.length, self.thoughts)
            self.done_with(i, end + 4 + size)
            self.clients[i].state = WAITING
            self.queue.append(Waiting(self.clients[i].socket, asked^))
        except problem:
            if APART not in String(problem):
                print("a request failed:", problem, flush=True)
            self.refuse(i, problem)

    def done_with(mut self, i: Int, n: Int):
        """Forgets the first bytes, which were a request."""
        var rest = List[UInt8](Span(self.clients[i].got)[n:])
        self.clients[i].got = rest^
        self.clients[i].told_to_go_on = False

    def allow(self, given: String) raises:
        if not self.key:
            return
        var right = String("Bearer ") + self.key
        var a = given.as_bytes()
        var b = right.as_bytes()
        var wrong = len(a) ^ len(b)
        for k in range(len(a)):  # always takes as long, so that the time says nothing about the key
            wrong |= Int(a[k] ^ b[k % len(b)])
        if wrong:
            raise refused(401, "wrong or missing API key", "invalid_api_key")

    def models(self) -> Value:
        var one = new_object()
        one.put("id", self.name)
        one.put("object", "model")
        one.put("created", 0)
        one.put("owned_by", "homelab-llm-engine")
        one.put("max_model_len", self.length)
        var out = new_object()
        out.put("object", "list")
        out.put("data", Value.of([one^]))
        return out^

    # Answers

    def answer(mut self, mut e: Engine, tok: Tokenizer, var job: Waiting) raises:
        var i = self.find(job.client)
        if i < 0:
            return  # it has not waited
        var asked = job.asked.copy()
        var out = Answer(self.name, asked)
        if asked.stream:
            self.send(i, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n" + out.begin())
        var start = seconds()
        var first = start
        var form = Form(asked.form.value()) if asked.form else Optional[Form]()
        var a = Answering(e, tok, asked.ids.copy(), asked.most, asked.picker(), asked.tools, form^, asked.openings.copy())
        while not a.finished and not out.stop.found:
            var events = out.add(a.next(e, tok))
            if len(a.written) == 1:
                first = seconds()
            self.look(tok, 0)
            i = self.find(job.client)
            if i < 0:
                break
            if events and asked.stream:
                self.send(i, events)
        if i >= 0:
            var events = out.end(a.rest(tok) if not out.stop.found else List[Piece](), a.complete, a.tokens(), len(a.written), a.reading.reused)
            if asked.stream:
                self.clients[i].state = LEAVING
                self.send(i, events)
            else:
                self.reply(i, 200, out.whole())
                if self.find(job.client) >= 0:  # it may have sent its next request already
                    self.hear(tok, self.find(job.client))
        if len(out.calls):
            self.thoughts.add(out.calls[0]["id"].text, out.thinking)
        var n = len(a.written)
        var ms = (seconds() - first) * 1e3 / Float64(max(n - 1, 1))
        var new = a.tokens() - a.reading.reused
        print(t"{a.tokens()} tokens, {new} new ones read in {tenths((first - start) * 1e3)} ms; {n} written, {tenths(ms)} ms each", "; the client left" if i < 0 else "", sep="", flush=True)


struct Answer(Movable):
    """What the client gets, in the form of OpenAI's API."""

    var about: Value  # what every part of it says
    var stream: Bool
    var count: Bool
    var stop: StopText
    var text: String
    var thinking: String
    var calls: List[Value]
    var reason: String
    var usage: Value

    def __init__(out self, name: String, asked: Asked):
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
        return "data: " + one.json() + "\n\n"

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
        """Takes what is new. Returns the events of a stream for it."""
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
        """Closes the answer. Returns the last events of a stream."""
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
        return out + "data: [DONE]\n\n"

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


def word_of(status: Int) -> String:
    if status == 200:
        return "OK"
    if status == 400:
        return "Bad Request"
    if status == 401:
        return "Unauthorized"
    if status == 404:
        return "Not Found"
    return "Error"


def serve(mut e: Engine, tok: Tokenizer, var name: String, port: Int) raises:
    var s = Server(name^, e.length, port)
    print(t"ready: {s.name}, {e.length} tokens, ", "with" if s.key else "without", " a key", sep="", flush=True)
    while True:
        s.look(tok, 1000 if len(s.queue) == 0 else 0)
        if len(s.queue) == 0:
            continue
        var job = s.queue.pop(0)
        var client = job.client
        try:
            s.answer(e, tok, job^)
        except problem:
            print("failed:", problem, flush=True)
            e.forget()  # unknown how far it got
            var i = s.find(client)
            if i >= 0:
                s.refuse(i, refused(500, "the engine failed; its output says why"))
