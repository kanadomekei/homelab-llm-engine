"""Sorts what a model writes, token by token, into its thoughts, its answer, and its calls of tools.

Every model marks these in its own way. A reader gets the tokens one at a time from `add`, and gives back pieces as they become clear:

    ("thinking", text)    ("answer", text)    ("call", name)    ("arguments", text)

A call's name comes first, and its arguments, all of them together one JSON object, after it. `end` gives what is left at the end.
"""

import json
import re


class Text:
    """Tokens to text while they come. A character can take several tokens; it is held back until the last one is there."""

    def __init__(self, decode):
        self.decode, self.ids, self.shown, self.at = decode, [], 0, 0

    def add(self, token):
        """The new text, which may be empty. Decodes only the last few tokens, together with those before them that change how they look."""
        self.ids.append(token)
        before, now = self.decode(self.ids[self.at : self.shown]), self.decode(self.ids[self.at :])
        if now.endswith("\ufffd"):  # stands for a character that is not complete
            return ""
        self.at, self.shown = self.shown, len(self.ids)
        return now[len(before) :]

    def end(self):
        before, now = self.decode(self.ids[self.at : self.shown]), self.decode(self.ids[self.at :])
        self.at = self.shown = len(self.ids)
        return now[len(before) :]


class Reader:
    """For a model without marks: everything is the answer.

    `ids`: the prompt, for models whose prompt can end inside a thought. `tools`: their descriptions, for models that do not write
    of what type an argument is.
    """

    def __init__(self, tok, ids=(), tools=None):
        self.tok, self.kind = tok, "answer"
        self.text = self.new_text()

    def new_text(self):
        return Text(self.tok.decode)

    @property
    def answering(self):
        """Whether the next token belongs to the answer's text."""
        return self.kind == "answer"

    def pieces(self, text):
        return [(self.kind, text)] if text else []

    def add(self, token):
        return self.pieces(self.text.add(token))

    def end(self):
        return self.pieces(self.text.end())


class HarmonyReader(Reader):
    """gpt-oss: messages with a header, <|channel|>name<|message|>text<|end|>. A call names its tool in the header: to=functions.name"""

    CHANNELS = {"analysis": "thinking", "final": "answer", "commentary": "answer"}

    def __init__(self, tok, ids=(), tools=None):
        super().__init__(tok)
        mark = lambda text: tok.encode(text)[0]
        self.message, self.start = mark("<|message|>"), mark("<|start|>")
        self.stops = {mark(s) for s in ("<|end|>", "<|call|>", "<|return|>")}
        self.header = []  # the tokens of the header that is being written, or None inside a message

    @property
    def answering(self):
        return self.header is None and self.kind == "answer"

    def add(self, token):
        if token == self.start:
            self.header = []
        elif self.header is None and token in self.stops:
            left, self.header = self.end(), []
            return left
        elif self.header is None:
            return super().add(token)
        elif token != self.message:
            self.header.append(token)
        else:
            header, self.header, self.text = self.tok.decode_all(self.header), None, self.new_text()
            to = re.search(r"to=(?:functions\.)?([\w.-]+)", header)
            channel = re.search(r"<\|channel\|>\s*(\w+)", header)
            self.kind = "arguments" if to else self.CHANNELS.get(channel and channel[1], "answer")
            return [("call", to[1])] if to else []
        return []


class GemmaReader(Reader):
    """Gemma 4: <|channel>thought\\n...<channel|> and <|tool_call>call:name{...}<tool_call|>, with arguments in a form of its own."""

    def __init__(self, tok, ids=(), tools=None):
        super().__init__(tok)
        mark = lambda text: tok.encode(text)[0]
        self.think, self.thought = mark("<|channel>"), mark("<channel|>")
        self.call, self.called = mark("<|tool_call>"), mark("<tool_call|>")
        self.inside = None  # the tokens of a call that is being written
        self.name = ""  # what the thought begins with: its channel's name and a line's end
        last = lambda token: max((i for i, t in enumerate(ids) if t == token), default=-1)
        if last(self.think) > last(self.thought):
            for token in ids[last(self.think) :]:
                self.add(token)

    @property
    def answering(self):
        return self.inside is None and self.kind == "answer"

    def add(self, token):
        if self.inside is not None:
            if token != self.called:
                self.inside.append(token)
                return []
            made, self.inside = self.made(), None
            return made
        if token in (self.think, self.thought, self.call):
            left = self.end()
            self.text = self.new_text()
            self.kind = "thinking" if token == self.think else "answer"
            self.name = "thought\n" if token == self.think else ""
            self.inside = [] if token == self.call else None
            return left
        return super().add(token)

    def pieces(self, text):
        while text and self.name:  # not part of the thought itself
            if text[0] != self.name[0]:
                self.name = ""
                break
            text, self.name = text[1:], self.name[1:]
        return super().pieces(text)

    def end(self):
        if self.inside is not None:  # a call that was cut off
            made, self.inside = self.made(), None
            return made
        return super().end()

    def made(self):
        text = self.tok.decode_all(self.inside)
        name, brace, rest = text.partition("{")
        name = name.strip().removeprefix("call:").strip()
        return [("call", name), ("arguments", gemma_arguments(brace + rest))] if name else []


QUOTE = '<|"|>'


def gemma_arguments(text):
    """{city:<|"|>Oslo<|"|>,days:3} as JSON. What cannot be read is handed on as it is, for the caller to see."""
    at = 0

    def expect(mark):
        nonlocal at
        if not text.startswith(mark, at):
            raise ValueError(f"{mark!r} expected at {at}")
        at += len(mark)

    def quoted():
        nonlocal at
        expect(QUOTE)
        begin, at = at, text.index(QUOTE, at)
        at += len(QUOTE)
        return text[begin : at - len(QUOTE)]

    def items(close, one):
        """One after the other, with commas between, until `close`."""
        nonlocal at
        at += 1
        found = []
        while text[at] != close:
            found.append(one())
            if text[at] != close:
                expect(",")
        at += 1
        return found

    def pair():
        nonlocal at
        if text.startswith(QUOTE, at):
            key = quoted()
        else:
            begin, at = at, text.index(":", at)
            key = text[begin:at].strip().strip('"')
        expect(":")
        return key, value()

    def value():
        nonlocal at
        if text[at] == "{":
            return dict(items("}", pair))
        if text[at] == "[":
            return items("]", value)
        if text.startswith(QUOTE, at):
            return quoted()
        begin, at = at, re.compile(r"[,}\]]|$").search(text, at).start()
        word = text[begin:at].strip()
        try:
            return json.loads(word)
        except ValueError:
            return word

    try:
        read = value()
        if at != len(text) or not isinstance(read, dict):
            raise ValueError("more than one object")
        return json.dumps(read, ensure_ascii=False)
    except (ValueError, IndexError):
        return text


class QwenReader(Reader):
    """Qwen3.5 and 3.6: <think>...</think> before the answer, and <tool_call> with its name and arguments in tags. The prompt opens the thought."""

    def __init__(self, tok, ids=(), tools=None):
        super().__init__(tok)
        marks = (tok.encode(text)[0] for text in ("<think>", "</think>", "<tool_call>", "</tool_call>"))
        self.think, self.thought, self.call, self.called = marks
        self.types = {
            t["function"]["name"]: t["function"].get("parameters", {}).get("properties", {})
            for t in tools or ()
        }
        self.inside = None  # the tokens of a call that is being written
        self.first = False  # whether empty lines still belong to the mark before
        self.lines = ""  # line ends in a thought, held back as the last ones belong to the mark after it
        last = lambda token: max((i for i, t in enumerate(ids) if t == token), default=-1)
        if last(self.think) > last(self.thought):
            for token in ids[last(self.think) :]:
                self.add(token)

    @property
    def answering(self):
        return self.inside is None and self.kind == "answer"

    def add(self, token):
        if self.inside is not None:
            if token != self.called:
                self.inside.append(token)
                return []
            made, self.inside = self.made(), None
            return made
        if token in (self.think, self.thought, self.call):
            left = self.end()
            self.text, self.lines, self.first = self.new_text(), "", True
            self.kind = "thinking" if token == self.think else "answer"
            self.inside = [] if token == self.call else None
            return left
        return super().add(token)

    def pieces(self, text):
        if self.first:
            text = text.lstrip("\n")
            self.first = not text
        if self.kind == "thinking":
            text = self.lines + text
            shown = text.rstrip("\n")
            text, self.lines = shown, text[len(shown) :]
        return super().pieces(text)

    def end(self):
        if self.inside is not None:  # a call that was cut off
            made, self.inside = self.made(), None
            return made
        return super().end()

    def made(self):
        text = self.tok.decode_all(self.inside)
        name = re.search(r"<function=([^>\n]+)>", text)
        if not name:
            return []
        types, arguments = self.types.get(name[1], {}), {}
        for key, value in re.findall(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", text, re.S):
            arguments[key] = typed(value, types.get(key, {}))
        return [("call", name[1]), ("arguments", json.dumps(arguments, ensure_ascii=False))]


def typed(text, schema):
    """An argument written without quotes, as the type its tool asks for. Without one, a number, list or object is what it looks like."""
    kinds = schema.get("type", []) if isinstance(schema, dict) else []
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if "string" in kinds and (len(kinds) == 1 or text != "null"):
        return text
    try:
        return json.loads(text)
    except ValueError:
        return {"True": True, "False": False, "None": None}.get(text, text)
