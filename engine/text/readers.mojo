"""Sorts what a model writes, token by token, into its thoughts, its answer, and its calls of tools.

Every model marks these in its own way. The reader gets the tokens one at a time from `add`, and gives back pieces as they become clear.
A call's name comes first, and its arguments, all of them together one JSON object, after it. `end` gives what is left at the end.
"""

from core.json import *
from text.tokenizer import Tokenizer

comptime THINKING = 0
comptime ANSWER = 1
comptime CALL = 2  # its text is the tool's name
comptime ARGUMENTS = 3


struct Piece(Copyable, Movable):
    var kind: Int
    var text: String

    def __init__(out self, kind: Int, var text: String):
        self.kind = kind
        self.text = text^


def is_name(b: UInt8) -> Bool:
    """A letter, a digit or _"""
    return 48 <= b <= 57 or 65 <= b <= 90 or 97 <= b <= 122 or b == 95 or b >= 128


def after(text: String, mark: String, also: String = "") -> String:
    """The first name that stands after `mark`: letters, digits, _ and what is in `also`. There may be blanks between."""
    var s = text.as_bytes()
    var m = mark.as_bytes()
    for i in range(len(s) - len(m)):
        if s[i : i + len(m)] != m:
            continue
        var from_ = i + len(m)
        while not also and from_ < len(s) and is_blank(s[from_]):
            from_ += 1
        var end = from_
        while end < len(s) and (is_name(s[end]) or chr(Int(s[end])) in also):
            end += 1
        if end > from_:
            return text_of(s[from_:end])
    return ""


struct AnswerReader(Movable):
    var style: String
    var kind: Int  # what is being written
    var bytes: List[UInt8]  # of a character whose other tokens are still to come
    var types: Value  # of the tools' arguments: {tool: {argument: schema}}
    var inside: Optional[List[Int]]  # the tokens of a header, or of a call, that is being written
    var name: String  # what a thought of Gemma 4 begins with: its channel's name and a line's end
    var trims: Bool  # Qwen, LFM: empty lines around the marks are not part of a text
    var first: Bool  # then whether empty lines still belong to the mark before
    var lines: String  # and line ends in a thought, held back as the last ones belong to the mark after it
    var open: Int  # the marks: a thought or a header begins
    var close: Int  # a thought or a header ends
    var call: Int  # a call begins
    var called: Int  # and ends
    var stops: List[Int]  # gpt-oss: a message ends

    def __init__(out self, tok: Tokenizer, prompt: List[Int], tools: Value) raises:
        """`prompt`: the tokens before the answer, which may end inside a thought. `tools`: those it can call."""
        self.style = tok.style
        self.kind = ANSWER
        self.bytes = List[UInt8]()
        self.types = new_object()
        self.inside = None
        self.name = ""
        self.trims = self.style == "qwen" or self.style == "lfm"
        self.first = False
        self.lines = ""
        self.call = -1
        self.called = -1
        self.stops = List[Int]()
        if self.style == "gpt-oss":
            self.open = tok.mark("<|start|>")
            self.close = tok.mark("<|message|>")
            self.stops = [tok.mark("<|end|>"), tok.mark("<|call|>"), tok.mark("<|return|>")]
            self.inside = List[Int]()
            return
        if self.style == "gemma":
            self.open = tok.mark("<|channel>")
            self.close = tok.mark("<channel|>")
            self.call = tok.mark("<|tool_call>")
            self.called = tok.mark("<tool_call|>")
        else:
            self.open = tok.mark("<think>")
            self.close = tok.mark("</think>")
            self.call = tok.mark("<|tool_call_start|>" if self.style == "lfm" else "<tool_call>")
            self.called = tok.mark("<|tool_call_end|>" if self.style == "lfm" else "</tool_call>")
            for i in range(len(tools)):
                var f = tools[i]["function"]
                self.types.put(f["name"].text, f.get("parameters").get("properties"))
        for i in range(len(prompt) - 1, -1, -1):
            if prompt[i] == self.close:
                break
            if prompt[i] == self.open:
                for k in range(i, len(prompt)):
                    _ = self.add(tok, prompt[k])
                break

    def answering(self) -> Bool:
        """Whether the next token belongs to the answer's text."""
        return not self.inside and self.kind == ANSWER

    def thinking(self) -> Bool:
        return self.kind == THINKING

    def add(mut self, tok: Tokenizer, token: Int) raises -> List[Piece]:
        if self.style == "gpt-oss":
            return self.harmony(tok, token)
        if self.inside:
            if token != self.called:
                self.inside.value().append(token)
                return []
            return self.made(tok)
        if token == self.open or token == self.close or token == self.call:
            var left = self.end(tok)
            self.kind = THINKING if token == self.open else ANSWER
            self.name = "thought\n" if self.style == "gemma" and token == self.open else ""
            self.first = self.trims
            self.lines = ""
            if token == self.call:
                self.inside = List[Int]()
            return left^
        return self.pieces(self.text(tok, token))

    def text(mut self, tok: Tokenizer, token: Int) -> String:
        """What this token adds. A character can take several tokens; it is held back until the last one is there."""
        if tok.is_mark(token):
            return ""
        self.bytes.extend(tok.word(token))
        var n = 0
        while n < len(self.bytes):
            var more = letter_length(self.bytes, n)
            if more == 0:
                break
            n += max(more, 1)
        var out = readable(Span(self.bytes)[:n])
        var rest = List[UInt8](Span(self.bytes)[n:])
        self.bytes = rest^
        return out^

    def pieces(mut self, var text: String) -> List[Piece]:
        while text and self.name:  # not part of the thought itself
            if text.as_bytes()[0] != self.name.as_bytes()[0]:
                self.name = ""
                break
            var rest = without(text, 1)
            text = rest^
            rest = without(self.name, 1)
            self.name = rest^
        if self.first:
            text = without_lines(text, begin=True)
            self.first = not text
        if self.kind == THINKING and self.trims:
            var all = self.lines + text
            var shown = without_lines(all, begin=False)
            self.lines = without(all, shown.byte_length())
            text = shown^
        if not text:
            return []
        return [Piece(self.kind, text^)]

    def end(mut self, tok: Tokenizer) raises -> List[Piece]:
        if self.inside and self.style != "gpt-oss":  # a call that was cut off
            return self.made(tok)
        if self.inside:
            return []
        var left = readable(self.bytes)
        self.bytes.clear()
        return self.pieces(left^)

    # gpt-oss: messages with a header, <|channel|>name<|message|>text<|end|>. A call names its tool in the header: to=functions.name

    def harmony(mut self, tok: Tokenizer, token: Int) raises -> List[Piece]:
        if token == self.open:
            self.inside = List[Int]()
        elif not self.inside and token in self.stops:
            var left = self.end(tok)
            self.inside = List[Int]()
            return left^
        elif not self.inside:
            return self.pieces(self.text(tok, token))
        elif token != self.close:
            self.inside.value().append(token)
        else:
            var header = tok.decode_all(self.inside.value())
            self.inside = None
            self.bytes.clear()
            var to = after(header, "to=", ".-")
            if to.startswith("functions.") and to != "functions.":
                var short = without(to, 10)
                to = short^
            var channel = after(header, "<|channel|>")
            self.kind = ARGUMENTS if to else THINKING if channel == "analysis" else ANSWER
            if to:
                return [Piece(CALL, to^)]
        return []

    def made(mut self, tok: Tokenizer) raises -> List[Piece]:
        """A call, now that it is complete."""
        var text = tok.decode_all(self.inside.value())
        self.inside = None
        if self.style == "gemma":  # call:name{...}, with arguments in a form of its own
            var brace = text.find("{")
            var name = String(text_of(text.as_bytes()[: brace.value()]) if brace else text)
            name = String(String(name.strip()).removeprefix("call:").strip())
            var rest = text_of(text.as_bytes()[brace.value() :]) if brace else String()
            if not name:
                return []
            return [Piece(CALL, name^), Piece(ARGUMENTS, gemma_arguments(rest))]
        if self.style == "lfm":
            return python_calls(text)
        var name = between(text, "<function=", ">", 0)
        if not name[0] or "\n" in name[0]:
            return []
        var types = self.types.get(name[0])
        var all = new_object()
        var place = 0
        while True:  # <parameter=name>\nvalue\n</parameter>
            var key = between(text, "<parameter=", ">", place)
            if key[1] < 0:
                break
            place = key[1]
            if not key[0] or "\n" in key[0]:
                continue
            var value = between(text, "", "</parameter>", place)
            if value[1] < 0:
                break
            place = value[1]
            var x = String(value[0].removeprefix("\n"))
            all.put(key[0], typed(String(x.removesuffix("\n")), types.get(key[0])))
        return [Piece(CALL, name[0]), Piece(ARGUMENTS, all.json())]


def without(text: String, n: Int) -> String:
    """Without its first `n` bytes."""
    return text_of(text.as_bytes()[n:])


def without_lines(text: String, begin: Bool) -> String:
    """Without the line ends that it begins or ends with."""
    var s = text.as_bytes()
    var a = 0
    var b = len(s)
    while begin and a < b and s[a] == 10:
        a += 1
    while not begin and a < b and s[b - 1] == 10:
        b -= 1
    return text_of(s[a:b])


def between(text: String, open: String, close: String, place: Int) -> Tuple[String, Int]:
    """The first text between two marks from byte `place` on, and where it goes on after them, or -1."""
    var rest = text_of(text.as_bytes()[place:])
    var a = rest.find(open) if open else Optional(0)
    if not a:
        return ("", -1)
    var from_ = a.value() + open.byte_length()
    var inner = without(rest, from_)
    var b = inner.find(close)
    if not b:
        return ("", -1)
    return (text_of(inner.as_bytes()[: b.value()]), place + from_ + b.value() + close.byte_length())


def typed(text: String, schema: Value) -> Value:
    """An argument written without quotes, as the type its tool asks for. Without one, a number, list or object is what it looks like."""
    var kinds = schema.get("type")
    if kinds.kind == TEXT and kinds.text == "string":
        return Value.of(text)
    if kinds.kind == LIST:
        for i in range(len(kinds)):
            if kinds[i].text == "string" and (len(kinds) == 1 or text != "null"):
                return Value.of(text)
    try:
        return parse(text)
    except:
        if text == "True" or text == "False":
            return Value.of(text == "True")
        return Value() if text == "None" else Value.of(text)


# Gemma 4's arguments: {city:<|"|>Oslo<|"|>,days:3}

comptime QUOTE = '<|"|>'


def gemma_arguments(text: String) -> String:
    """As JSON. What cannot be read is handed on as it is, for the caller to see."""
    try:
        var r = GemmaArguments(text)
        var v = r.value(0)
        if r.at != len(r.s) or v.kind != OBJECT:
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
            var v = Value(OBJECT if c == 123 else LIST)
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


# LFM2.5's calls: [weather(city='Oslo', days=3), now()], written like Python


def python_calls(text: String) -> List[Piece]:
    """What cannot be read of a call is left out; the calls before it stay."""
    var out = List[Piece]()
    var r = PythonCalls(text)
    try:
        r.expect(91)
        while not r.takes(93):
            var name = r.word(also=".-")
            var all = new_object()
            r.expect(40)
            out.append(Piece(CALL, name^))
            out.append(Piece(ARGUMENTS, "{}"))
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
            var v = Value(LIST)
            while not self.takes(93):
                v.append(self.value(depth + 1))
                if not self.takes(44) and not self.comes(93):
                    raise Error("a comma expected")
            return v^
        if self.takes(123):
            var v = Value(OBJECT)
            while not self.takes(125):
                var key = self.value(depth + 1)
                self.expect(58)
                var one = self.value(depth + 1)
                v.put(key.text if key.kind == TEXT else key.json(), one^)
                if not self.takes(44) and not self.comes(125):
                    raise Error("a comma expected")
            return v^
        var word = self.word(also="+-.")
        if word == "True" or word == "False":
            return Value.of(word == "True")
        if word == "None":
            return Value()
        return parse(word)  # a number, or true, false and null as in JSON
