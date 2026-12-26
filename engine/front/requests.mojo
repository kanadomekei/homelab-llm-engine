"""What a program asks for in the form of OpenAI's API, checked and turned into a job for the engine."""

from std.ffi import external_call

from text.forms import Form
from core.json import *
from core.picking import Picker
from text.tokenizer import Tokenizer

comptime APART = "\x1f"  # between the parts of an error that goes to the client


def refused(status: Int, message: String, code: String = "") -> Error:
    """A request that cannot be answered, with the HTTP status."""
    return Error(status, APART, code, APART, message)


struct Asked(Copyable, Movable):
    """A question, ready for the engine."""

    var ids: List[Int]
    var tools: Value
    var most: Int  # tokens to write
    var temperature: Float64
    var top_k: Int
    var top_p: Float64
    var min_p: Float64
    var start: Int  # of the random numbers, -1 for any
    var form: Optional[Value]  # the schema of the answer; MISSING for any object
    var openings: List[List[Int]]
    var stops: List[String]
    var stream: Bool
    var count: Bool  # a stream says at its end how many tokens there were

    def __init__(out self, body: Value, tok: Tokenizer, length: Int, thoughts: Thoughts) raises:
        var given = body.get("messages")
        if given.kind != LIST or len(given) == 0:
            raise refused(400, "messages must be a list of messages")
        for m in given.items[]:
            if m.kind != OBJECT:
                raise refused(400, "messages must be a list of messages")
        if number(body, "n", 1, 1000, 1) != 1:
            raise refused(400, "only one answer at a time (n = 1)")
        var messages = new_list()
        for m in given.items[]:
            messages.append(message_of(m, thoughts))
        var must = List[String]()
        self.tools = tools_of(body, must)
        self.form = None
        var told = form_of(body, self.form)
        if told and messages[0]["role"].text in ("system", "developer"):
            var first = messages[0]
            first.put("content", first["content"].text + "\n\n" + told)
        elif told:
            var m = new_object()
            m.put("role", "system")
            m.put("content", told)
            messages.items[].insert(0, m^)
        var effort = body.get("reasoning_effort")
        var more = body.get("chat_template_kwargs")
        if not effort.exists() and "enable_thinking" in more:
            effort = Value.of("medium" if more["enable_thinking"].true() else "none")
        if effort.exists() and effort.text not in ("none", "minimal", "low", "medium", "high", "xhigh"):
            raise refused(400, "reasoning_effort must be none, low, medium or high")
        var how = "low" if effort.text == "minimal" else "high" if effort.text == "xhigh" else effort.text
        try:
            self.ids = tok.chat(messages, self.tools, how)
        except problem:  # a template refuses some orders of messages in its own words
            raise refused(400, String("the model's chat template refuses these messages: ", problem))
        var room = length - len(self.ids)
        if room < 1:
            raise refused(400, String("the conversation has ", len(self.ids), " tokens, and there is room for ", length), "context_length_exceeded")
        var asked = number(body, "max_completion_tokens", 1, 1e9, number(body, "max_tokens", 1, 1e9, Float64(room)))
        self.most = min(Int(asked), room)
        var u = tok.usual.copy()
        self.temperature = number(body, "temperature", 0, 2, u["temperature"].as_float())
        self.top_k = Int(number(body, "top_k", 0, 1e6, u["top_k"].as_float()))
        self.top_p = number(body, "top_p", 0, 1, u["top_p"].as_float())
        self.min_p = number(body, "min_p", 0, 1, u["min_p"].as_float())
        self.start = Int(number(body, "seed", 0, 9.2e18, -1))
        self.openings = List[List[Int]]()
        if len(must):
            self.form = None
            for name in must:
                self.openings.append(tok.begin_call(name, self.ids))
        self.stops = List[String]()
        var stop = body.get("stop")
        if stop.kind == TEXT and stop.text:
            self.stops.append(stop.text)
        elif stop.true():
            for s in stop.items[]:
                if s.kind != TEXT or not s.text:
                    raise refused(400, "stop must be a text or a list of texts")
                self.stops.append(s.text)
            if stop.kind != LIST:
                raise refused(400, "stop must be a text or a list of texts")
        self.stream = body.get("stream").true()
        self.count = body.get("stream_options").get("include_usage").true()

    def picker(self) -> Picker:
        return Picker(self.temperature, self.top_k, self.top_p, self.min_p, self.start)


struct Thoughts(Movable):
    """What the model thought before its last calls of tools, by the calls' ids: few programs send it back, and the model needs it."""

    var ids: List[String]
    var texts: List[String]

    def __init__(out self):
        self.ids = List[String]()
        self.texts = List[String]()

    def get(self, id: String) -> String:
        for i in range(len(self.ids)):
            if self.ids[i] == id:
                return self.texts[i]
        return ""

    def add(mut self, var id: String, var text: String):
        self.ids.append(id^)
        self.texts.append(text^)
        if len(self.ids) > 500:
            _ = self.ids.pop(0)
            _ = self.texts.pop(0)


def plain(x: Float64) -> String:
    return String(Int(x)) if x == Float64(Int(x)) else String(x)


def number(body: Value, name: String, low: Float64, high: Float64, default: Float64) raises -> Float64:
    var v = body.get(name)
    if not v.exists():
        return default
    if v.kind == INT or v.kind == REAL:
        var x = v.as_float()
        if low <= x <= high:
            return x
    raise refused(400, String(name, " must be a number from ", plain(low), " to ", plain(high)))


def text_in(content: Value) raises -> String:
    """A message's text, which may come in parts."""
    if not content.exists():
        return ""
    if content.kind == TEXT:
        return content.text
    var out = String()
    if content.kind == LIST:
        var good = True
        for p in content.items[]:
            good = good and p.get("type").text == "text"
            out += p.get("text").text
        if good:
            return out^
    raise refused(400, "only text can be read, no images or files")


def message_of(m: Value, thoughts: Thoughts) raises -> Value:
    """A message of the request, checked, in the form of `Tokenizer.chat`."""
    var role = m.get("role").text
    if role not in ("system", "developer", "user", "assistant", "tool"):
        raise refused(400, "a message's role must be system, developer, user, assistant or tool")
    var out = new_object()
    out.put("role", role)
    out.put("content", text_in(m.get("content")))
    if role == "tool":
        var id = m.get("tool_call_id")
        out.put("tool_call_id", id.copy() if id.exists() else Value())
    if role == "assistant" and m.get("tool_calls").true():
        var calls = new_list()
        for t in m["tool_calls"].items[]:
            var f = t.get("function")
            if f.get("name").kind != TEXT:
                raise refused(400, "a tool call needs a function with a name and arguments")
            var arguments = f.get("arguments")
            if not arguments.true():
                arguments = new_object()
            if arguments.kind == TEXT:  # OpenAI's API sends them as a text
                try:
                    arguments = parse(arguments.text)
                except:
                    pass
            var made = new_object()
            made.put("name", f["name"])
            made.put("arguments", arguments^)
            var call = new_object()
            var id = t.get("id")
            call.put("id", id.copy() if id.exists() else Value())
            call.put("function", made^)
            calls.append(call^)
        if len(calls) == 0:
            raise refused(400, "a tool call needs a function with a name and arguments")
        var thought = m.get("reasoning_content") if m.get("reasoning_content").true() else m.get("reasoning")
        out.put("reasoning_content", thought.text if thought.true() else thoughts.get(calls[0]["id"].text))
        out.put("tool_calls", calls^)
    return out^


def tools_of(body: Value, mut must: List[String]) raises -> Value:
    """The tools' descriptions, and in `must` the names of those the answer must begin with, if it must."""
    var tools = body.get("tools")
    var choice = body.get("tool_choice")
    if body.get("functions").true():
        raise refused(400, "functions are the old form: use tools")
    if not tools.true() or choice.text == "none":
        return Value()
    if tools.kind != LIST:
        raise refused(400, "tools must be a list of functions with names")
    var out = new_list()
    var names = List[String]()
    for t in tools.items[]:
        var f = t.get("function")
        if f.get("name").kind != TEXT:
            raise refused(400, "tools must be a list of functions with names")
        names.append(f["name"].text)
        var about = new_object()
        about.put("description", "")
        about.put("parameters", new_object())
        for i in range(len(f)):
            if f[i].true():
                about.put(f.keys[][i], f[i])
        var one = new_object()
        one.put("type", "function")
        one.put("function", about^)
        out.append(one^)
    if choice.kind == OBJECT:
        var name = choice.get("function").get("name")
        if name.kind != TEXT:
            raise refused(400, "tools must be a list of functions with names")
        if name.text not in names:
            raise refused(400, String("tool_choice names '", name.text, "', which is not among the tools"))
        must.append(name.text)
    elif choice.text == "required":
        must = names^
    elif choice.true() and choice.text != "auto":
        raise refused(400, "tool_choice must be none, auto, required or a function")
    return out^


def form_of(body: Value, mut form: Optional[Value]) raises -> String:
    """The schema that the answer must fit, if any, and what to tell the model about it."""
    var wanted = body.get("response_format")
    var kind = wanted.get("type").text
    if not wanted.true() or kind == "text":
        return ""
    if kind == "json_object":
        form = Value(MISSING)
        return ""
    if kind != "json_schema":
        raise refused(400, "response_format must be text, json_object or json_schema")
    var about = wanted.get("json_schema")
    var schema = about.get("schema")
    if schema.kind != OBJECT:
        raise refused(400, "response_format needs a json_schema with a schema")
    try:
        _ = Form(schema)
    except problem:
        raise refused(400, String("response_format: ", problem))
    form = schema.copy()
    var told = String("# Response Formats\n\n## ") + (about.get("name").text if about.get("name").true() else "answer") + "\n\n"
    if about.get("description").true():
        told += "// " + about["description"].text + "\n\n"
    return told + schema.json()  # the form in which gpt-oss has learned it


struct StopText(Movable):
    """Hands an answer on until one of the texts `stops` appears in it."""

    var stops: List[String]
    var kept: String
    var found: Bool
    var longest: Int

    def __init__(out self, var stops: List[String]):
        self.kept = ""
        self.found = False
        self.longest = 0
        for s in stops:
            self.longest = max(self.longest, s.byte_length() - 1)
        self.stops = stops^

    def add(mut self, new: String, last: Bool = False) -> String:
        var text = self.kept + new
        var n = text.byte_length()
        var end = -1
        for s in self.stops:
            var i = text.find(s)
            if i and (end < 0 or i.value() < end):
                end = i.value()
        self.found = end >= 0
        if not self.found:  # a stop text may have begun at the end
            end = n if last else max(n - self.longest, 0)
            while 0 < end < n and text.as_bytes()[end] & 0xC0 == 0x80:  # not in the middle of a letter
                end -= 1
        self.kept = "" if self.found else text_of(text.as_bytes()[end:])
        return text_of(text.as_bytes()[:end])


def new_id(n: Int) -> String:
    """So many random letters. Not from the random numbers that a request can choose."""
    var bytes = List[UInt8](length=n, fill=0)
    _ = external_call["getrandom", Int](Int(bytes.unsafe_ptr()), n, UInt32(0))
    var out = List[UInt8]()
    for b in bytes:
        out.append("0123456789abcdef".as_bytes()[Int(b & 15)])
    return text_of(out)
