"""A question from the CLI, turned into a job for the engine. The CLI has checked its form (cli/src/openai.rs). What only the tokenizer or
the grammar can tell is refused here."""

from base.json import *
from text.forms import Form
from text.picking import Picker
from text.tokenizer import Tokenizer


struct Refusal(Copyable, Movable):
    """Why a question cannot be answered, in words for whoever asked."""

    var message: String
    var code: String  # as in OpenAI's API, "" for none

    def __init__(out self, var message: String, var code: String = ""):
        self.message = message^
        self.code = code^


struct Question(Copyable, Movable):
    var ids: List[Int]
    var tools: Value
    var most: Int  # tokens to write
    var temperature: Float64
    var top_k: Int
    var top_p: Float64
    var min_p: Float64
    var seed: Int  # of the random numbers, -1 for any
    var form: Optional[Value]  # the schema of the answer; MISSING for any object
    var openings: List[List[Int]]
    var forgotten: Int  # questions at the beginning that there was no room for, with their answers

    def __init__(out self, asked: Value, tok: Tokenizer, length: Int) raises Refusal:
        """`asked`: see service.mojo."""
        self.tools = asked.get("tools")
        self.form = None
        self.forgotten = 0
        self.openings = List[List[Int]]()
        var messages = asked.get("messages")
        var form = asked.get("form")
        var effort = asked.get("effort").text
        var begin = asked.get("begin")
        if form.exists():
            var schema = form.get("schema")
            self.form = schema.copy() if schema.exists() else Value(MISSING)
            if schema.exists():
                try:
                    _ = Form(schema)
                except problem:
                    raise Refusal(String("response_format: ", problem))
                add_instructions(messages, about_form(form))
            if begin.true():  # a call has a form of its own
                self.form = None
        try:
            self.ids = tok.chat(messages, self.tools, effort)
            if asked.get("forget").true():
                var last = messages[len(messages) - 1]
                var room = length - min(512, length // 2)  # the rest is for the answer
                if len(self.ids) > room and len(tok.chat(Value.of([last^]), self.tools, effort)) <= room:
                    while len(self.ids) > room:
                        _ = messages.items[].pop(0)
                        _ = messages.items[].pop(0)
                        self.forgotten += 1
                        self.ids = tok.chat(messages, self.tools, effort)
                if len(self.ids) > room:
                    raise Error("too long")
        except problem:  # a template refuses some orders of messages in its own words
            if String(problem) == "too long":
                raise Refusal("the question is too long", "context_length_exceeded")
            raise Refusal(String("the model's chat template refuses these messages: ", problem))
        var room = length - len(self.ids)
        if room < 1:
            raise Refusal(String("the conversation has ", len(self.ids), " tokens, and there is room for ", length), "context_length_exceeded")
        self.most = min(asked.get("most").number, room) if asked.get("most").exists() else room
        var u = tok.usual.copy()

        def chosen(name: String) raises {imm} -> Float64:
            return asked[name].as_float() if asked.get(name).exists() else u[name].as_float()

        try:
            self.temperature = chosen("temperature")
            self.top_k = Int(chosen("top_k"))
            self.top_p = chosen("top_p")
            self.min_p = chosen("min_p")
            for i in range(len(begin)):
                self.openings.append(tok.begin_call(begin[i].text, self.ids))
        except problem:
            raise Refusal(String(problem))
        self.seed = asked.get("seed").number if asked.get("seed").exists() else -1

    def picker(self) -> Picker:
        return Picker(self.temperature, self.top_k, self.top_p, self.min_p, self.seed)


def about_form(form: Value) -> String:
    """What to tell the model about it, as gpt-oss has learned it."""
    var told = String("# Response Formats\n\n## ") + (form.get("name").text if form.get("name").true() else "answer") + "\n\n"
    if form.get("description").true():
        told += "// " + form.get("description").text + "\n\n"
    return told + form.get("schema").json()


def add_instructions(messages: Value, told: String):
    """To those that the conversation begins with, or as such."""
    var first = messages[0]
    if first.get("role").text in ("system", "developer"):
        first.put("content", first.get("content").text + "\n\n" + told)
        return
    var m = new_object()
    m.put("role", "system")
    m.put("content", told)
    messages.items[].insert(0, m^)
