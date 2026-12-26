"""Compares the tokenizer and the readers with recorded cases. Usage: test_text PREPARED_FOLDER CASES.json FORMAT_FOLDER.

The cases come from Hugging Face's tokenizers, from jinja2, and from the readers that the engine had in Python (commit 0919d65).
"""

from std.sys import argv, exit

from base.json import *
from front.question import Question
from text.pieces import *
from text.readers import *
from base.system import read_text, seconds
from text.tokenizer import Tokenizer

comptime KINDS = ["thinking", "answer", "call", "arguments"]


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


def bool_of(form: Optional[Value]) -> Bool:
    return Bool(form)


def main() raises:
    var folder = String(argv()[1])
    var tok = Tokenizer(folder)
    var cases = parse(read_text(String(argv()[2])))
    var wrong = 0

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
            var made: Optional[Question] = None
            try:
                made = Question(v, tok, 1000)
            except refusal:
                asked.add(False, refusal.message)
                continue
            ref q = made.value()
            var same = q.ids == tok.encode("Hi") and bool_of(q.form) == v["form"].exists() and len(q.openings) == len(v["begin"])
            if v["most"].exists():
                same = same and q.most == 5 and q.temperature == 0.5 and q.top_k == 20 and q.top_p == 0.9 and q.min_p == 0.1 and q.seed == 3
            else:
                same = same and q.most == 1000 - len(q.ids) and q.temperature == tok.usual["temperature"].as_float() and q.seed == -1
            asked.add(same, String(line))
    wrong += asked.end() + Int(asked.all == 0)

    var chats = Tally("whole conversations")
    some = cases["chat"]
    for i in range(len(some)):
        if some[i][3].kind == TEXT:  # else its template refuses it, which is the CLI's part (cli/src/template.rs)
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
                var kind = materialize[KINDS]()[p.kind]
                var n = len(made)
                if n and p.kind != CALL and made[n - 1][0].text == kind:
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
        one.add(said == String(ANSWER, "{} "), said)
        wrong += one.end()

    var begins = Tally("calls on demand")
    some = cases["begin"]
    for i in range(len(some)):
        begins.add(tok.begin_call("weather", numbers_of(some[i][0])) == numbers_of(some[i][1]), String(i))
    wrong += begins.end()
    if wrong:
        exit(1)
