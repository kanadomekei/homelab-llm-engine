"""A question from the CLI, turned into a job for the engine. The CLI has checked its form (cli/src/http/openai.rs), and made one text
of its messages (cli/src/template.rs). What only the tokenizer or the grammar can tell is refused here."""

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
    var thought: Int  # of these, at most so many for thinking; -1 for any number
    var temperature: Float64
    var top_k: Int
    var top_p: Float64
    var min_p: Float64
    var seed: Int  # of the random numbers, -1 for any
    var form: Optional[Value]  # the schema of the answer; MISSING for any object
    var openings: List[List[Int]]

    def __init__(out self, asked: Value, tok: Tokenizer, length: Int) raises Refusal:
        """`asked`: see service.mojo."""
        self.tools = asked.get("tools")
        self.form = None
        self.openings = List[List[Int]]()
        var form = asked.get("form")
        var begin = asked.get("begin")
        if form.exists():
            var schema = form.get("schema")
            self.form = schema.copy() if schema.exists() else Value(Kind.MISSING)
            if schema.exists():
                try:
                    _ = Form(schema)
                except problem:
                    raise Refusal(String("response_format: ", problem))
            if begin.true():  # a call has a form of its own
                self.form = None
        self.ids = tok.encode(asked.get("prompt").text, numbers_of(asked.get("plain")))
        var room = length - len(self.ids)
        if room < max(asked.get("least").number, 1):
            raise Refusal(String("the conversation has ", len(self.ids), " tokens, and there is room for ", length), "context_length_exceeded")
        self.most = min(asked.get("most").number, room) if asked.get("most").exists() else room
        self.thought = -1
        if asked.get("thought").exists():  # and some of the room stays for the answer
            self.thought = min(asked.get("thought").number, self.most * 3 // 4)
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
