"""What the models of one family have in common, and others do differently: how they cut words, mark thoughts, and write calls."""

from base.json import Value
from text.grammar import Grammar
from text.letters import Cutter, Letters
from text.pieces import Says, Piece


struct Family(Copyable, Movable):
    """A new family is a file like the others here, and a line in known.mojo."""

    var thought: Tuple[String, String]  # the marks before and after a thought
    var end_thought: Tuple[String, String]  # what stands between a thought and an answer, and between a thought and an answer or a call
    var call: Tuple[String, String]  # the marks before and after a call
    var cut: def(Cutter, Letters, Int) thin -> Int  # where the word that begins at this letter ends
    var begin_call: def(String, Bool) thin -> String  # what a call of this tool begins with; whether a thought is still open
    var calls: def(String, Value) thin raises -> List[Piece]  # what was between the marks of a call; the tools' {name: parameters}
    var form: def(mut Grammar, Value) thin raises -> Int  # what may stand between the marks of a call of one of these tools; with headers, after to=
    var thought_begins: String  # words that are not part of the thought
    var may_think_first: Bool  # it can begin with a thought where the prompt has not begun one
    var empty_lines: Bool  # those around the marks are not part of a text
    var message: String  # the mark that begins every part of an answer; what the part is, the next mark says. Or ""
    var headers: Bool  # its answers are messages with headers
    var header: def(String) thin -> Tuple[Says, String]  # what a message with this header is, and the tool it calls, or ""

    def __init__(
        out self,
        *,
        var thought: Tuple[String, String],
        var end_thought: Tuple[String, String],
        var call: Tuple[String, String],
        cut: def(Cutter, Letters, Int) thin -> Int,
        begin_call: def(String, Bool) thin -> String,
        calls: def(String, Value) thin raises -> List[Piece],
        form: def(mut Grammar, Value) thin raises -> Int,
        var thought_begins: String = "",
        may_think_first: Bool = False,
        empty_lines: Bool = False,
        var message: String = "",
        headers: Bool = False,
        header: def(String) thin -> Tuple[Says, String] = no_header,
    ):
        self.thought = thought^
        self.end_thought = end_thought^
        self.call = call^
        self.cut = cut
        self.begin_call = begin_call
        self.calls = calls
        self.form = form
        self.thought_begins = thought_begins^
        self.may_think_first = may_think_first
        self.empty_lines = empty_lines
        self.message = message^
        self.headers = headers
        self.header = header

    def marks(self) -> List[String]:
        """Those without which an answer cannot be sorted."""
        var out: List[String] = [self.thought[0], self.thought[1]]
        if self.headers:
            out.extend(["<|end|>", "<|call|>", "<|return|>"])
        else:
            out.extend([self.call[0], self.call[1]])
        if self.message:
            out.append(self.message)
        return out^


def no_header(text: String) -> Tuple[Says, String]:
    return (Says.ANSWER, "")
