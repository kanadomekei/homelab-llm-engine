"""LFM2.5: calls written like Python, <|tool_call_start|>[weather(city='Oslo', days=3), now()]<|tool_call_end|>."""

from base.json import *
from text.families.family import Family
from text.grammar import ALWAYS, Grammar, Part, PartKind, allowed
from text.letters import Cutter, LETTER, Letters
from text.pieces import *


def lfm() -> Family:
    return Family(
        thought=("<think>", "</think>"),
        end_thought=("</think>", "</think>"),
        call=("<|tool_call_start|>", "<|tool_call_end|>"),
        cut=cut,
        begin_call=begin_call,
        calls=python_calls,
        form=form,
        empty_lines=True,
    )


def cut(c: Cutter, t: Letters, i: Int) -> Int:
    return c.words(t, i, LETTER, 3)  # as Llama 3


def form(mut g: Grammar, tools: Value) raises -> Int:
    var texts = List[Int]()
    for q in [39, 34]:
        var quote = g.one([(q, q)])
        var plain = g.one([(0, q - 1), (q + 1, 91), (93, 255)])
        var escaped = g.every([g.one([(92, 92)]), g.one([(0, 255)])])
        texts.append(g.every([quote, g.times(g.any([plain, escaped]), 0, ALWAYS), quote]))
    var text = g.any(texts^)
    var value = g.add(Part(PartKind.named, []))
    var pair = g.every([text, g.colon, value])
    var kinds: List[Int] = [text, g.number, g.inside("[", "]", g.listed(value, 0, ALWAYS)), g.inside("{", "}", g.listed(pair, 0, ALWAYS))]
    for word in ["True", "False", "None", "true", "false", "null"]:
        kinds.append(g.text(word))
    g.all[value].parts = kinds^
    var any_key = g.times(g.one([(48, 57), (65, 90), (95, 95), (97, 122), (128, 255)]), 1, ALWAYS)
    var all = List[Int]()
    for tool in tools.items[]:
        var keys = List[Int]()
        var only = allowed(tool)
        if only:
            for key in only.value():
                keys.append(g.text(key))
        else:
            keys.append(any_key)
        var arguments = g.nothing
        if len(keys):
            arguments = g.listed(g.every([g.any(keys^), g.text("="), value]), 0, ALWAYS)
        all.append(g.every([g.text(tool["function"]["name"].text), g.inside("(", ")", arguments)]))
    return g.inside("[", "]", g.listed(g.any(all^), 1, ALWAYS))


def begin_call(name: String, in_thought: Bool) -> String:
    return ("</think>" if in_thought else "") + "<|tool_call_start|>[" + name + "("


def python_calls(text: String, tools: Value) raises -> List[Piece]:
    """What cannot be read of a call is left out; the calls before it stay."""
    var out = List[Piece]()
    var r = PythonCalls(text)
    try:
        r.expect(91)
        while not r.takes(93):
            var name = r.word(also=".-")
            var all = new_object()
            r.expect(40)
            out.append(Piece(Says.CALL, name^))
            out.append(Piece(Says.ARGUMENTS, "{}"))
            while not r.takes(41):
                var key = r.word()
                r.expect(61)
                var one = r.value(0)
                all.put(key^, one^)
                out[len(out) - 1].text = all.json()
                if not r.takes(44) and not r.comes(41):
                    raise Error("a comma expected")
            if not r.takes(44) and not r.comes(93):
                raise Error("a comma expected")
    except:
        pass
    return out^


struct PythonCalls(Movable):
    var s: List[UInt8]
    var at: Int

    def __init__(out self, text: String):
        self.s = List[UInt8](text.as_bytes())
        self.at = 0

    def comes(mut self, c: UInt8) -> Bool:
        while self.at < len(self.s) and is_blank(self.s[self.at]):
            self.at += 1
        return self.at < len(self.s) and self.s[self.at] == c

    def takes(mut self, c: UInt8) -> Bool:
        var here = self.comes(c)
        self.at += Int(here)
        return here

    def expect(mut self, c: UInt8) raises:
        if not self.takes(c):
            raise Error("something else expected")

    def word(mut self, also: String = "") raises -> String:
        _ = self.comes(0)
        var from_ = self.at
        while self.at < len(self.s) and (is_name(self.s[self.at]) or chr(Int(self.s[self.at])) in also):
            self.at += 1
        if self.at == from_:
            raise Error("a name expected")
        return text_of(Span(self.s)[from_ : self.at])

    def quoted(mut self, quote: UInt8) raises -> String:
        var out = List[UInt8]()
        while True:
            if self.at >= len(self.s):
                raise Error("cut off")
            var c = self.s[self.at]
            self.at += 1
            if c == quote:
                return readable(out)
            if c != 92 or self.at >= len(self.s):
                out.append(c)
                continue
            c = self.s[self.at]
            self.at += 1
            if c == 110:  # \n, \r and \t
                out.append(10)
            elif c == 114:
                out.append(13)
            elif c == 116:
                out.append(9)
            elif c == 117 and self.at + 4 <= len(self.s):  # \u and four digits
                add_letter(out, atol(text_of(Span(self.s)[self.at : self.at + 4]), 16))
                self.at += 4
            elif c == 92 or c == 39 or c == 34 or c == 47:
                out.append(c)
            else:  # not an escape in Python either
                out.append(92)
                out.append(c)

    def value(mut self, depth: Int) raises -> Value:
        if depth > DEEPEST:
            raise Error("too deep")
        for quote in [UInt8(39), UInt8(34)]:
            if self.takes(quote):
                return Value.of(self.quoted(quote))
        if self.takes(91):
            var v = Value(Kind.LIST)
            while not self.takes(93):
                v.append(self.value(depth + 1))
                if not self.takes(44) and not self.comes(93):
                    raise Error("a comma expected")
            return v^
        if self.takes(123):
            var v = Value(Kind.OBJECT)
            while not self.takes(125):
                var key = self.value(depth + 1)
                self.expect(58)
                var one = self.value(depth + 1)
                v.put(key.text if key.kind == Kind.TEXT else key.json(), one^)
                if not self.takes(44) and not self.comes(125):
                    raise Error("a comma expected")
            return v^
        var word = self.word(also="+-.")
        if word == "True" or word == "False":
            return Value.of(word == "True")
        if word == "None":
            return Value()
        return parse(word)  # a number, or true, false and null as in JSON
