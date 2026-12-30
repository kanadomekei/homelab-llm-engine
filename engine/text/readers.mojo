"""Sorts what a model writes, token by token, into its thoughts, its answer, and its calls of tools.

Every model marks these in its own way. The reader gets the tokens one at a time from `add`, and gives back pieces as they become clear.
A call's name comes first, and its arguments, all of them together one JSON object, after it. `end` gives what is left at the end.
"""

from base.json import *
from text.families.family import Family
from text.pieces import *
from text.tokenizer import Tokenizer

struct AnswerReader(Movable):
    var family: Family
    var kind: Says  # what is being written
    var bytes: List[UInt8]  # of a character whose other tokens are still to come
    var types: Value  # of the tools' arguments: {tool: {argument: schema}}
    var inside: Optional[List[Int]]  # the tokens of a header, or of a call, that is being written
    var name: String  # what is still to come of `Family.thought_begins`
    var first: Bool  # whether empty lines still belong to the mark before
    var lines: String  # and line ends in a thought, held back as the last ones belong to the mark after it
    var open: Int  # the marks: a thought or a header begins
    var close: Int  # a thought or a header ends
    var call: Int  # a call begins
    var called: Int  # and ends
    var between: Bool  # two messages, or in the name that stands before the mark of what a message is: nothing of it is shown
    var stops: List[Int]  # a message with a header ends
    var ends_call: Int  # and the one of these after a call
    var tool: String  # that the last header has called
    var can_call: Bool  # whether there are tools
    var object: Object  # the arguments that are being written

    def __init__(out self, tok: Tokenizer, prompt: List[Int], tools: Value) raises:
        """`prompt`: the tokens before the answer, which may end inside a thought. `tools`: those it can call."""
        self.family = tok.family.copy()
        self.kind = Says.ANSWER
        self.bytes = List[UInt8]()
        self.types = new_object()
        self.inside = None
        self.name = ""
        self.first = False
        self.lines = ""
        self.call = -1
        self.called = -1
        self.between = False
        self.stops = List[Int]()
        self.ends_call = -1
        self.tool = ""
        self.can_call = True
        self.object = Object()
        self.open = tok.mark(self.family.thought[0])
        self.close = tok.mark(self.family.thought[1])
        if self.family.headers:
            self.stops = [tok.mark("<|end|>"), tok.mark("<|call|>"), tok.mark("<|return|>")]
            self.ends_call = self.stops[1]
            self.inside = List[Int]()
            return
        self.call = tok.mark(self.family.call[0])
        self.called = tok.mark(self.family.call[1])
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
        if self.family.message and len(prompt):
            self.between = prompt[len(prompt) - 1] == self.close

    def has_called(self) -> Bool:
        """Whether a message that was a call is over, and no other has begun: the answer may end here."""
        return self.between and self.kind == Says.CALL

    def answering(self) -> Bool:
        """Whether the next token belongs to the answer's text."""
        return not self.inside and not self.between and self.kind == Says.ANSWER

    def thinking(self) -> Bool:
        """Whether the next token belongs to a thought, if it does not end it."""
        return not self.inside and self.kind == Says.THINKING

    def add(mut self, tok: Tokenizer, token: Int) raises -> List[Piece]:
        if self.family.headers:
            return self.with_headers(tok, token)
        if self.inside:
            if token != self.called:
                self.inside.value().append(token)
                return []
            self.between = Bool(self.family.message)
            return self.made(tok)
        if self.family.message and tok.is_mark(token):
            var text_begins = self.between
            self.between = token == self.close or tok.decode_all([token]) == self.family.message
            if text_begins and not self.between:
                self.kind = Says.ANSWER
        elif self.between:
            return []
        if token == self.open or token == self.close or token == self.call:
            var left = self.end(tok)
            self.kind = Says.THINKING if token == self.open else Says.ANSWER
            self.name = self.family.thought_begins if token == self.open else ""
            self.first = self.family.empty_lines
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
        if self.kind == Says.THINKING and self.family.empty_lines:
            var all = self.lines + text
            var shown = without_lines(all, begin=False)
            self.lines = without(all, shown.byte_length())
            text = shown^
        if self.kind == Says.ARGUMENTS:  # what comes after the object is a slip
            var inside = self.object.part(text)
            text = inside^
        if not text:
            return []
        return [Piece(self.kind, text^)]

    def end(mut self, tok: Tokenizer) raises -> List[Piece]:
        if self.inside and not self.family.headers:  # a call that was cut off
            return self.made(tok)
        if self.inside:
            return []
        var left = readable(self.bytes)
        self.bytes.clear()
        return self.pieces(left^)

    def with_headers(mut self, tok: Tokenizer, token: Int) raises -> List[Piece]:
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
            var about = self.family.header(tok.decode_all(self.inside.value()))
            self.inside = None
            self.bytes.clear()
            self.kind = about[0]
            self.object = Object()
            if about[1] and not self.can_call:  # it takes the form it was asked for, or a word of it, for a tool
                self.kind = Says.ANSWER
            elif about[1]:
                self.tool = about[1]
                return [Piece(Says.CALL, about[1])]
        return []

    def made(mut self, tok: Tokenizer) raises -> List[Piece]:
        """A call, now that it is complete."""
        var text = tok.decode_all(self.inside.value())
        self.inside = None
        if self.family.message:
            self.kind = Says.CALL
        return self.family.calls(text, self.types)
