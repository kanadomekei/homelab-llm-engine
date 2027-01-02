"""Compares the tokenizer and the readers with recorded cases. Usage: test_text PREPARED_FOLDER CASES.json FORMAT_FOLDER.

The cases come from Hugging Face's tokenizers, from jinja2, and from the readers that the engine had in Python (commit 0919d65).
"""

from std.sys import argv, exit

from base.json import *
from front.question import Question
from text.families.known import family_of
from text.limit import ENOUGH, ThoughtLimit
from text.pieces import *
from text.readers import *
from base.system import read_text, seconds
from text.tokenizer import Tokenizer


struct Tally(Movable):
    var name: String
    var all: Int
    var wrong: Int

    def __init__(out self, var name: String):
        self.name = name^
        self.all = 0
        self.wrong = 0

    def add(mut self, right: Bool, about: String):
        self.all += 1
        self.wrong += Int(not right)
        if not right and self.wrong <= 4:
            print("  ", about)

    def end(self) -> Int:
        print("OK  " if self.wrong == 0 else "FAIL", self.name + ":", self.all - self.wrong, "of", self.all)
        return self.wrong


def with_limit(tok: Tokenizer, most: Int, tools: Value, thought: String, after: List[String]) raises -> Tuple[String, String, Int]:
    """What becomes of a model that thinks this, and says one of `after` each time that its thought is ended: all thoughts, the answer,
    and how many tokens it could think."""
    var headers = tok.family.headers
    var begin = tok.encode("<|channel|>analysis<|message|>" if headers else tok.family.thought[0] + tok.family.thought_begins)
    var r = AnswerReader(tok, List[Int]() if headers else begin.copy(), tools)
    r.can_call = tools.true()
    var limit = ThoughtLimit(most)
    if headers:
        for id in begin:
            _ = r.add(tok, id)
            limit.note(tok, r)
    var before = limit.thought
    var todo = tok.encode(thought)
    var out: List[String] = ["", ""]
    var free = 0
    var times = 0
    while True:
        var token = limit.next()
        if limit.times > times:
            todo = tok.encode(after[times])
            times += 1
        elif token < 0 and times == 0:
            free += 1
        if token < 0:
            if len(todo) == 0:
                break
            token = todo.pop(0)
        for p in r.add(tok, token):
            out[p.kind.number] += p.text
        limit.note(tok, r)
    for p in r.end(tok):
        out[p.kind.number] += p.text
    return (out[0], out[1], free + before)


def main() raises:
    var folder = String(argv()[1])
    var tok = Tokenizer(folder)
    var cases = parse(read_text(String(argv()[2])))
    var wrong = 0

    var marks = Tally("marks that a family needs")
    for name in tok.family.marks():
        marks.add(tok.is_mark(tok.mark(name)) and tok.decode_all([tok.mark(name)]) == name, name)
    var missing = String("nothing")
    try:
        tok.check_marks(family_of("gemma" if tok.family.headers else "gpt-oss"))  # the vocabulary of another family
    except problem:
        missing = String(problem)
    marks.add(missing.startswith("the model's vocabulary has no mark <|"), missing)
    wrong += marks.end()

    var texts = Tally("texts to tokens")
    var back = Tally("and back")
    var tokens = 0
    var took = 0.0
    var some = cases["encode"]
    for i in range(len(some)):
        var text = some[i][0].text
        var t = seconds()
        var ids = tok.encode(text)
        took += seconds() - t
        tokens += len(ids)
        var right = numbers_of(some[i][1])
        var about = String()
        if ids != right:
            var k = 0
            while k < min(len(ids), len(right)) and ids[k] == right[k]:
                k += 1
            about = String(t"text {i}, token {k}: ") + tok.decode_all(List[Int](Span(ids)[max(k - 2, 0) : min(k + 3, len(ids))])) + " instead of " + tok.decode_all(List[Int](Span(right)[max(k - 2, 0) : min(k + 3, len(right))]))
        texts.add(ids == right, about)
        if tok.composer:  # NFC has changed some texts, but changes nothing a second time
            back.add(tok.encode(tok.decode_all(ids)) == ids, String("text ", i))
        else:
            back.add(tok.decode_all(ids) == (text.replace("▁", " ") if not tok.cutter else text), String("text ", i))
    print("    ", Int(Float64(tokens) / took), "tokens a second")
    wrong += texts.end() + back.end()

    var names = Tally("names of marks as plain text")
    for token in range(len(tok.is_mark_)):
        var name = readable(tok.word(token))
        if tok.is_mark(token) and name:
            var ids = tok.encode("a " + name + name, [2, 2 + name.byte_length()])
            var good = tok.decode_all(ids).replace("▁", " ") == "a " + name + name
            for id in ids:
                good = good and id != token
            names.add(good, name)
            names.add(tok.encode("a " + name + name, [2])[len(tok.encode("a " + name + name, [2])) - 1] == token, name)
    wrong += names.end()

    var asked = Tally("questions")
    for line in read_text(String(argv()[3]) + "/lines.txt").split("\n"):
        if line.startswith("> ask "):
            var v = parse(String(line.split(" ", 3)[3]))
            var made: Optional[Question]
            try:
                made = Question(v, tok, 1000)
            except refusal:
                asked.add(False, refusal.message)
                continue
            ref q = made.value()
            var same = q.ids == tok.encode("Hi") and Bool(q.form) == v["form"].exists() and len(q.openings) == len(v["begin"])
            if v["most"].exists():
                same = same and q.most == 5 and q.temperature == 0.5 and q.top_k == 20 and q.top_p == 0.9 and q.min_p == 0.1 and q.seed == 3 and q.thought == 3
            else:
                same = same and q.most == 1000 - len(q.ids) and q.temperature == tok.usual["temperature"].as_float() and q.seed == -1 and q.thought == -1
            asked.add(same, String(line))
    wrong += asked.end() + Int(asked.all == 0)

    var numbers = Tally("numbers in a question")
    for word in ["9223372036854775807", "-9223372036854775808", "1000000000000000000", "-0", "12"]:
        var v = parse(word)
        numbers.add(v.kind == Kind.INT and v.number == atol(word), word)
    for word in ["9223372036854775808", "-9223372036854775809", "12345678901234567890123", "1e3", "5.0"]:
        var v = parse(word)
        numbers.add(v.kind == Kind.REAL and v.json() == word, word)
    for both in [("9200000000000000000", 9200000000000000000), ("1e3", 1000), ("5.0", 5), ("7", 7)]:
        var q = parse(String('{"prompt": "Hi", "seed": ', both[0], ', "most": 5.0, "thought": 3.0, "top_k": 2e1}'))
        try:
            var made = Question(q, tok, 1000)
            numbers.add(made.seed == both[1] and made.most == 5 and made.thought == 3 and made.top_k == 20, String(both[0], " became ", made.seed))
        except refusal:
            numbers.add(False, refusal.message)
    wrong += numbers.end()

    var refused = Tally("questions that are refused")
    for pair in [
        ('"top_n": 5', "the engine does not know 'top_n' in a question"),
        ('"seed": 1.5', "'seed' must be a whole number"),
        ('"seed": 1e300', "'seed' must be a whole number"),
        ('"most": "many"', "'most' must be a whole number"),
        ('"thought": 0.5', "'thought' must be a whole number"),
        ('"top_k": 1.5', "'top_k' must be a whole number"),
        ('"form": {"schema": {"type": "object", "properties": ["a"]}}', "response_format: the schema's 'properties' must be an object"),
        ('"tools": [{"function": {"name": "", "parameters": {}}}]', "every tool needs a name"),
        ('"tools": [{"function": {"description": "", "parameters": {}}}]', "every tool needs a name"),  # what the CLI makes of an empty one
        ('"tools": [{"function": {"name": 5}}]', "every tool needs a name"),
        ('"tools": [{"function": {"name": "a"}}, {"type": "function"}]', "every tool needs a name"),
        ('"tools": "weather"', "tools: no answer can fit the schema"),
    ]:
        var message = String("nothing")
        var q = parse(String('{"prompt": "Hi", ', pair[0], "}"))
        try:
            _ = Question(q, tok, 1000)
        except refusal:
            message = refusal.message
        refused.add(message == pair[1], String(pair[0], ": ", message))
    wrong += refused.end()

    var chats = Tally("whole conversations")
    some = cases["chat"]
    for i in range(len(some)):
        if some[i][3].kind == Kind.TEXT:  # else its template refuses it, which is the CLI's part (cli/src/template.rs)
            var ids = tok.encode(some[i][3].text)
            chats.add(ids == numbers_of(some[i][4]), String(i, ":\n", tok.decode_all(ids), "\n  instead of\n", some[i][3].text))
    wrong += chats.end()

    var answers = Tally("answers, sorted")
    some = cases["read"]
    for i in range(len(some)):
        var c = some[i]
        var ids = numbers_of(c[0])
        var r = AnswerReader(tok, numbers_of(c[1]), c[2])
        var made = new_list()

        def note(pieces: List[Piece]) raises {mut made}:
            for p in pieces:
                var kind = String(p.kind)
                var n = len(made)
                if n and p.kind != Says.CALL and made[n - 1][0].text == kind:
                    made.items[][n - 1] = Value.of([Value.of(String(kind)), Value.of(made[n - 1][1].text + p.text)])
                else:
                    made.append(Value.of([Value.of(String(kind)), Value.of(p.text)]))

        for id in ids:
            note(r.add(tok, id))
        note(r.end(tok))
        answers.add(made == c[3], String(i, ": ", made.json(), "\n  instead of ", c[3].json(), "\n  from ", tok.decode_all(ids)))
    wrong += answers.end()

    var ends = Tally("where a call's arguments end")
    var parts: List[List[String]] = [["{}?", "", "{}"], ['{"a": "}{', '\\"]"}\n{}', '{"a": "}{\\"]"}'], ['{"a": [1, {"b": 2}]', "} x", '{"a": [1, {"b": 2}]}'], ["[1]", "{} x", "[1]{} x"]]
    for p in parts:
        var object = Object()
        var text = object.part(p[0]) + object.part(p[1])
        ends.add(text == p[2], text)
    wrong += ends.end()

    if tok.family.headers:  # gpt-oss may take the form it was asked for to be a tool
        var r = AnswerReader(tok, [], Value())
        r.can_call = False
        var said = String()
        for id in tok.encode("<|channel|>commentary to=functions.city <|constrain|>json<|message|>{}"):
            for p in r.add(tok, id):
                said += String(p.kind, p.text, " ")
        var one = Tally("a call without tools is the answer")
        one.add(said == String(Says.ANSWER, "{} "), said)
        wrong += one.end()

    var limits = Tally("thoughts that become too long")
    var words = "One two three four five six seven eight nine ten."
    var none = with_limit(tok, -1, Value(), words, [])
    limits.add(none[0] == words and none[1] == "", "without a limit: " + none[0] + "|" + none[1])
    none = with_limit(tok, 1000, Value(), words, [])
    limits.add(none[0] == words and none[1] == "", "a short one: " + none[0] + "|" + none[1])
    var cut = with_limit(tok, 5, Value(), words, ["Yes."])
    var enough = String(ENOUGH.strip())
    limits.add(cut[0].startswith("One two") and String(cut[0].strip()).endswith(enough) and "ten" not in cut[0] and cut[1] == "Yes." and cut[2] <= 6, String(cut[0], "|", cut[1], "|", cut[2]))
    cut = with_limit(tok, 2, Value(), "天🌧️🌧️🌧️🌧️", ["Yes."])
    limits.add("�" not in cut[0] and enough in cut[0] and cut[1] == "Yes.", String("letters of several tokens: ", cut[0], "|", cut[1]))
    if tok.family.headers:  # with tools it writes its next header itself, but may think only once
        var tools = parse('[{"type": "function", "function": {"name": "weather"}}]')
        cut = with_limit(tok, 5, tools, words, ["<|channel|>analysis<|message|>Still", "Yes."])
        limits.add(cut[1] == "Yes." and cut[0].count(enough) == 1, String("another thought: ", cut[0], "|", cut[1]))
        cut = with_limit(tok, 5, tools, words, ["<|channel|>final<|message|>Yes."])
        limits.add(cut[1] == "Yes.", String("its own header: ", cut[0], "|", cut[1]))
    wrong += limits.end()

    var begins = Tally("calls on demand")
    some = cases["begin"]
    for i in range(len(some)):
        begins.add(tok.begin_call("weather", numbers_of(some[i][0])) == numbers_of(some[i][1]), String(i))
    wrong += begins.end()
    if wrong:
        exit(1)
