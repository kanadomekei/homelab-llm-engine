"""Holds a call to its tools: only a tool that there is, arguments that can be read, and none that the tool forbids.

Models slip where calls get long: they close an object with a bracket, or ask for a tool they know from somewhere else. The program that
asked can only refuse such a call, and the model has to write it again, often with the same slip. Every family writes calls in its own way,
so each says what one looks like (`Family.form`). The next token is picked as always; only if it does not fit, one that fits is.
"""

from std.collections import Dict

from base.json import *
from text.forms import END, LONGEST_HEADER, NOWHERE, TextForm
from text.grammar import Grammar, allowed
from text.picking import Logits, Picker, likeliest
from text.pieces import Says, without
from text.readers import AnswerReader
from text.tokenizer import Tokenizer


struct CallForm(Movable):
    var form: TextForm
    var call: Int  # the state where a call begins; with headers, where the tool's name does
    var arguments: Dict[String, Int]  # with headers: the state where the arguments of each tool begin
    var state: Int  # NOWHERE outside of a call, or if something was written that did not come from here
    var inside: Bool  # a call, or the arguments of one
    var never: List[Int]  # marks that cannot be part of a call's text

    def __init__(out self, tok: Tokenizer, reader: AnswerReader, tools: Value) raises:
        var g = Grammar()
        var starts: List[Int] = [tok.family.form(g, tools)]
        if reader.family.headers:
            for i in range(len(tools)):
                starts.append(g.object_with(allowed(tools[i])))
        self.form = TextForm(g^, starts)
        self.call = self.form.begin(starts[0])
        self.arguments = Dict[String, Int]()
        for i in range(1, len(starts)):
            self.arguments[tools[i - 1]["function"]["name"].text] = self.form.begin(starts[i])
        self.state = NOWHERE
        self.inside = False
        self.never = tok.ends.copy()
        self.never.extend(Span(reader.stops))
        if reader.family.headers:
            self.never.append(reader.open)

    def note(mut self, tok: Tokenizer, reader: AnswerReader, token: Int):
        """After every token of the answer, once `reader` has it."""
        var before = self.inside
        if not reader.family.headers:
            self.inside = Bool(reader.inside)
            self.go_on(tok, token, self.call, before)
        elif reader.inside:  # the name stands somewhere in a header
            self.inside = False
            self.state = NOWHERE
            var header = tok.decode_all(reader.inside.value())
            var to = header.find("to=")
            if to:
                self.state = self.form.after(self.call, without(header, to.value() + 3).as_bytes())
        else:
            self.inside = reader.kind == Says.ARGUMENTS
            self.go_on(tok, token, self.arguments.get(reader.tool, NOWHERE), before)

    def go_on(mut self, tok: Tokenizer, token: Int, start: Int, before: Bool):
        if not self.inside:
            self.state = NOWHERE
        elif not before:
            self.state = start
        elif self.state != NOWHERE:
            self.state = self.form.after(self.state, tok.word(token))

    def end(self, reader: AnswerReader) -> Int:
        """The mark after what is being written."""
        if not reader.family.headers:
            return reader.called
        return reader.close if reader.inside else reader.ends_call

    def may_end(self) -> Bool:
        return END in self.form.states[self.state]

    def fits(mut self, tok: Tokenizer, reader: AnswerReader, token: Int) -> Bool:
        """Whether this token may come next. Outside of a call every one may."""
        if self.state == NOWHERE:
            return True
        if token == self.end(reader):
            return self.may_end()
        if token in self.never:
            return False
        var written = tok.word(token)
        return len(written) > 0 and self.form.after(self.state, written) != NOWHERE

    def pick(mut self, logits: Logits, tok: Tokenizer, reader: AnswerReader, mut picker: Picker, first: Int) -> Int:
        """`first` if that fits, else another token that does."""
        if self.state != NOWHERE and self.may_end():
            var lost = reader.family.headers and reader.inside and len(reader.inside.value()) >= LONGEST_HEADER
            if lost or len(self.form.states[self.state]) == 1:
                return self.end(reader)
        if self.fits(tok, reader, first):
            return first
        for n in [16, 1024, len(logits)]:  # nearly always one of the first few fits
            var fitting = List[Int]()
            for token in likeliest(logits, n):
                if self.fits(tok, reader, token):
                    fitting.append(token)
                    if not picker.chance:
                        break
            if len(fitting):
                return picker.among(logits, fitting)
        return first
