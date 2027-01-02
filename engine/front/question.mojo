"""A question from the CLI, turned into a job for the engine. The CLI has checked its form (cli/src/http/openai.rs), and made one text
of its messages (cli/src/template.rs). What only the tokenizer or the grammar can tell is refused here."""

from base.json import *
from text.calls import CallForm
from text.forms import TextForm
from text.picking import Picker
from text.readers import AnswerReader
from text.tokenizer import Tokenizer

comptime FIELDS = ["prompt", "plain", "least", "tools", "begin", "form", "most", "thought", "temperature", "top_k", "top_p", "min_p", "seed"]  # see service.mojo


struct Refusal(Copyable, Movable):
    """Why a question cannot be answered, in words for whoever asked."""

    var message: String
    var code: String  # as in OpenAI's API, "" for none

    def __init__(out self, var message: String, var code: String = ""):
        self.message = message^
        self.code = code^


struct Question(Movable):
    """All that is made from it is made here: what cannot be made is refused, and harms no other question."""

    var ids: List[Int]
    var most: Int  # tokens to write
    var thought: Int  # of these, at most so many for thinking; -1 for any number
    var temperature: Float64
    var top_k: Int
    var top_p: Float64
    var min_p: Float64
    var seed: Int  # of the random numbers, -1 for any
    var form: Optional[TextForm]  # what the answer must look like
    var reader: Optional[AnswerReader]  # always there; `Service.begin` takes these three out
    var calls: Optional[CallForm]  # and what its calls must look like, if there are tools
    var openings: List[List[Int]]

    def __init__(out self, asked: Value, tok: Tokenizer, length: Int) raises Refusal:
        """`asked`: see service.mojo."""
        for name in asked.keys[]:
            if name not in materialize[FIELDS]():  # else whoever asks would think that it is heeded
                raise Refusal(String("the engine does not know '", name, "' in a question"))
        self.form = None
        self.openings = List[List[Int]]()
        var form = asked.get("form")
        var begin = asked.get("begin")
        if form.exists():
            var schema = form.get("schema")
            try:
                self.form = TextForm(schema)
            except problem:
                raise Refusal(String("response_format: ", problem))
            if begin.true():  # a call has a form of its own
                self.form = None
        self.ids = tok.encode(asked.get("prompt").text, numbers_of(asked.get("plain")))
        var room = length - len(self.ids)
        var least: Int
        var most: Int
        var thought: Int
        try:
            least = whole_number(asked, "least", 1)
            most = whole_number(asked, "most", room)
            thought = whole_number(asked, "thought", -1)
            self.seed = whole_number(asked, "seed", -1)
        except problem:
            raise Refusal(String(problem))
        if room < max(least, 1):
            raise Refusal(String("the conversation has ", len(self.ids), " tokens, and there is room for ", length), "context_length_exceeded")
        self.most = min(most, room)
        self.thought = min(thought, self.most * 3 // 4)  # some of the room stays for the answer
        var tools = asked.get("tools")
        for i in range(len(tools)):
            if not tools[i].get("function").get("name").text:
                raise Refusal("every tool needs a name")
        try:
            var reader = AnswerReader(tok, self.ids, tools)
            reader.can_call = tools.true()
            self.calls = CallForm(tok, reader, tools) if tools.true() else Optional[CallForm]()
            self.reader = reader^
        except problem:
            raise Refusal(String("tools: ", problem))
        var u = tok.usual.copy()

        def chosen(name: String) raises {imm} -> Float64:
            return asked[name].as_float() if asked.get(name).exists() else u[name].as_float()

        try:
            self.temperature = chosen("temperature")
            self.top_k = whole_number(asked, "top_k", whole_number(u, "top_k", 0))
            self.top_p = chosen("top_p")
            self.min_p = chosen("min_p")
            for i in range(len(begin)):
                self.openings.append(tok.begin_call(begin[i].text, self.ids))
        except problem:
            raise Refusal(String(problem))

    def picker(self) -> Picker:
        return Picker(self.temperature, self.top_k, self.top_p, self.min_p, self.seed)


def whole_number(asked: Value, name: String, usual: Int) raises -> Int:
    """`usual` if nothing is asked for. 5.0 and 1e3 are whole numbers too."""
    var v = asked.get(name)
    if not v.exists():
        return usual
    if v.kind == Kind.INT:
        return v.number
    if v.kind == Kind.REAL and abs(v.as_float()) < 2.0**63 and v.as_float() == round(v.as_float()):
        return Int(v.as_float())
    raise Error("'", name, "' must be a whole number")
