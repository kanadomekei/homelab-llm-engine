"""Gemma 4: calls like <|tool_call>call:weather{city:<|"|>Oslo<|"|>,days:3}<tool_call|>."""

from base.json import *
from text.families.family import Family
from text.grammar import ALWAYS, Grammar, Part, PartKind, allowed
from text.letters import Cutter, LETTER, Letters
from text.pieces import *

comptime QUOTE = '<|"|>'


def gemma() -> Family:
    return Family(
        thought=("<|channel>", "<channel|>"),
        end_thought=("<channel|>", "<channel|>"),
        call=("<|tool_call>", "<tool_call|>"),
        cut=cut,
        begin_call=begin_call,
        calls=calls,
        form=form,
        thought_begins="thought\n",
        may_think_first=True,
    )


def cut(c: Cutter, t: Letters, i: Int) -> Int:
    return c.words(t, i, LETTER, 3)  # never asked: its tokens are made of letters, not of words


def form(mut g: Grammar, tools: Value) raises -> Int:
    var quoted = g.every([g.text(QUOTE), g.until(QUOTE)])
    var bare = g.times(g.one([(45, 46), (48, 57), (65, 90), (95, 95), (97, 122), (128, 255)]), 1, ALWAYS)
    var value = g.add(Part(PartKind.named, []))
    var object = g.every([g.text("{"), listed(g, g.every([g.any([bare, quoted]), g.text(":"), value])), g.text("}")])
    var list = g.every([g.text("["), listed(g, value), g.text("]")])
    g.all[value].parts = [quoted, g.number, g.text("true"), g.text("false"), g.text("null"), object, list]
    var all = List[Int]()
    for tool in tools.items[]:
        var arguments = object
        var only = allowed(tool)
        if only:
            var pairs = List[Int]()
            for key in only.value():
                pairs.append(g.every([g.text(key + ":"), value]))
            arguments = g.every([g.text("{"), listed(g, g.any(pairs^)) if len(only.value()) else g.nothing, g.text("}")])
        all.append(g.every([g.text("call:" + tool["function"]["name"].text), arguments]))
    return g.any(all^)


def listed(mut g: Grammar, item: Int) -> Int:
    """Its commas have no blanks after them."""
    return g.maybe(g.every([item, g.times(g.every([g.text(","), item]), 0, ALWAYS)]))


def begin_call(name: String, in_thought: Bool) -> String:
    return "<|tool_call>call:" + name + "{"


def calls(text: String, tools: Value) raises -> List[Piece]:
    var brace = text.find("{")
    var name = String(text_of(text.as_bytes()[: brace.value()]) if brace else text)
    name = String(String(name.strip()).removeprefix("call:").strip())
    var rest = text_of(text.as_bytes()[brace.value() :]) if brace else String()
    if not name:
        return []
    return [Piece(Says.CALL, name^), Piece(Says.ARGUMENTS, gemma_arguments(rest))]


def gemma_arguments(text: String) -> String:
    """As JSON. What cannot be read is handed on as it is, for the caller to see."""
    try:
        var r = GemmaArguments(text)
        var v = r.value(0)
        if r.at != len(r.s) or v.kind != Kind.OBJECT:
            raise Error("more than one object")
        return v.json()
    except:
        return text


struct GemmaArguments(Movable):
    var s: List[UInt8]
    var at: Int

    def __init__(out self, text: String):
        self.s = List[UInt8](text.as_bytes())
        self.at = 0

    def comes(self, mark: String) -> Bool:
        var m = mark.as_bytes()
        return self.at + len(m) <= len(self.s) and Span(self.s)[self.at : self.at + len(m)] == m

    def now(self) raises -> UInt8:
        if self.at >= len(self.s):
            raise Error("cut off")
        return self.s[self.at]

    def quoted(mut self) raises -> String:
        self.at += QUOTE.byte_length()
        var from_ = self.at
        while not self.comes(QUOTE):
            _ = self.now()
            self.at += 1
        self.at += QUOTE.byte_length()
        return text_of(Span(self.s)[from_ : self.at - QUOTE.byte_length()])

    def value(mut self, depth: Int) raises -> Value:
        if depth > DEEPEST:
            raise Error("too deep")
        var c = self.now()
        if c == 123 or c == 91:
            var v = Value(Kind.OBJECT if c == 123 else Kind.LIST)
            self.at += 1
            while self.now() != c + 2:
                if c == 123:
                    var key: String
                    if self.comes(QUOTE):
                        key = self.quoted()
                    else:
                        var from_ = self.at
                        while self.now() != 58:
                            self.at += 1
                        key = String(text_of(Span(self.s)[from_ : self.at]).strip().strip('"'))
                    if self.now() != 58:
                        raise Error("a colon expected")
                    self.at += 1
                    var one = self.value(depth + 1)
                    v.put(key^, one^)
                else:
                    v.append(self.value(depth + 1))
                if self.now() != c + 2:
                    if self.now() != 44:
                        raise Error("a comma expected")
                    self.at += 1
            self.at += 1
            return v^
        if self.comes(QUOTE):
            return Value.of(self.quoted())
        var from_ = self.at
        while self.at < len(self.s) and self.s[self.at] != 44 and self.s[self.at] != 125 and self.s[self.at] != 93:
            self.at += 1
        var word = String(text_of(Span(self.s)[from_ : self.at]).strip())
        try:
            return parse(word)
        except:
            return Value.of(word)
