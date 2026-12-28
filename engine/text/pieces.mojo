"""What an answer is made of once it is sorted, and small tools for taking a text apart."""

from base.json import *


@fieldwise_init
struct Says(Equatable, TrivialRegisterPassable, Writable):
    """What a piece is. It is written as the CLI knows it (format/lines.txt)."""

    var number: Int

    comptime THINKING = Self(0)
    comptime ANSWER = Self(1)
    comptime CALL = Self(2)  # its text is the tool's name
    comptime ARGUMENTS = Self(3)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("thinking" if self == Self.THINKING else "answer" if self == Self.ANSWER else "call" if self == Self.CALL else "arguments")


struct Piece(Copyable, Movable):
    var kind: Says
    var text: String

    def __init__(out self, kind: Says, var text: String):
        self.kind = kind
        self.text = text^


struct Object(Copyable, Movable):
    """Finds the end of a JSON object that comes in pieces. A text that does not begin with one has no end."""

    var depth: Int
    var quoted: Bool
    var escaped: Bool
    var over: Bool
    var other: Bool  # it is no object

    def __init__(out self):
        self.other = False
        self.depth = 0
        self.quoted = False
        self.escaped = False
        self.over = False

    def part(mut self, text: String) -> String:
        """What of `text` belongs to the object."""
        var s = text.as_bytes()
        for i in range(len(s)):
            if self.other:
                return text
            if self.over:
                return text_of(s[:i])
            var b = s[i]
            if self.quoted:
                if self.escaped:
                    self.escaped = False
                elif b == 92:  # a backslash
                    self.escaped = True
                elif b == 34:
                    self.quoted = False
            elif self.depth == 0 and b != 123:
                self.other = not is_blank(b)
            elif b == 34:
                self.quoted = True
            elif b == 123 or b == 91:  # { [
                self.depth += 1
            elif b == 125 or b == 93:
                self.depth -= 1
                self.over = self.depth <= 0
        return text


def is_name(b: UInt8) -> Bool:
    """A letter, a digit or _"""
    return 48 <= b <= 57 or 65 <= b <= 90 or 97 <= b <= 122 or b == 95 or b >= 128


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
