"""Compares the tokenizer, the chat template and the readers with recorded cases. Usage: test_text PREPARED_FOLDER CASES.json.

The cases come from Hugging Face's tokenizers, from jinja2, and from the readers that the engine had in Python (commit 0919d65).
"""

from std.sys import argv, exit

from base.json import *
from text.pieces import *
from text.readers import *
from base.system import read_text, seconds
from text.tokenizer import Tokenizer

comptime KINDS = ["thinking", "answer", "call", "arguments"]


def ids_of(v: Value) -> List[Int]:
    var out = List[Int]()
    for i in range(len(v)):
        out.append(v[i].number)
    return out^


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


def undated(text: String) -> String:
    """Without today's date, which gpt-oss is told: the cases are from another day."""
    var parts = text.split("Current date: ")
    return text if len(parts) != 2 else String(parts[0]) + String(parts[1][byte=10:])


def main() raises:
    var folder = String(argv()[1])
    var tok = Tokenizer(folder, parse(read_text(folder + "/model.json"))["tokens"])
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
        var right = ids_of(some[i][1])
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

    var chats = Tally("conversations to tokens")
    some = cases["chat"]
    for i in range(len(some)):
        var c = some[i]
        var ids = List[Int]()
        var problem = String()
        try:
            ids = tok.chat(c[0], c[1], c[2].text)
        except e:
            problem = String(e)
        if c[3].kind == TEXT:
            chats.add(Bool(problem), String(i, ": no problem, where there should be ", c[3].text))
        else:
            var right = ids_of(c[3])
            var fits = ids == right or undated(tok.decode_all(ids)) == undated(tok.decode_all(right))
            chats.add(fits, String(i, ": ", problem) if problem else String(i, ":\n", tok.decode_all(ids), "\n  instead of\n", tok.decode_all(right)))
    wrong += chats.end()

    var answers = Tally("answers, sorted")
    some = cases["read"]
    for i in range(len(some)):
        var c = some[i]
        var ids = ids_of(c[0])
        var r = AnswerReader(tok, ids_of(c[1]), c[2])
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
        begins.add(tok.begin_call("weather", ids_of(some[i][0])) == ids_of(some[i][1]), String(i))
    wrong += begins.end()
    if wrong:
        exit(1)
