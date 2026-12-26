"""Asks for a line in the terminal, and notices Ctrl+C while an answer is written.

The terminal hands over every key as it is pressed, so that Ctrl+C is a key like any other and never breaks into the GPU's work.
"""

from std.ffi import external_call

from core.json import add_letter, letter_at, letter_length, text_of
from core.system import peek

comptime CTRL_C = 3
comptime ENTER = 13
comptime ESCAPE = 27
comptime NO_KEY = -1
comptime CLOSED = -2
# Keys that send several bytes
comptime LEFT = 0x110000
comptime RIGHT = 0x110001
comptime UP = 0x110002
comptime DOWN = 0x110003
comptime HOME = 0x110004
comptime LAST = 0x110005
comptime DELETE = 0x110006
comptime PASTE = 0x110007
comptime PASTED = 0x110008
comptime UNKNOWN_KEY = 0x110009


def say(text: String, end: String = "\n"):
    print(text, end=end, flush=True)


def faint(text: String) -> String:
    return "\x1b[2m" + text + "\x1b[0m"


def waiting(fd: Int32, milliseconds: Int) -> Bool:
    """Whether there is something to read."""
    var ask: List[Int32] = [fd, 1]  # a struct pollfd: the file, and what to wait for
    var n = external_call["poll", Int32](Int(ask.unsafe_ptr()), 1, Int32(milliseconds))
    _ = ask^
    return n > 0


def width(letter: Int) -> Int:
    """How many places of the terminal a letter takes."""
    if 0x300 <= letter < 0x370 or 0x200B <= letter <= 0x200F or 0xFE00 <= letter <= 0xFE0F:
        return 0
    if letter < 0x1100:
        return 1
    if letter <= 0x115F or 0x2E80 <= letter <= 0xA4CF and letter != 0x303F or 0xAC00 <= letter <= 0xD7A3 or 0xF900 <= letter <= 0xFAFF:
        return 2
    if 0xFE30 <= letter <= 0xFE6F or 0xFF00 <= letter <= 0xFF60 or 0xFFE0 <= letter <= 0xFFE6 or 0x1F300 <= letter <= 0x1F64F or 0x1F900 <= letter <= 0x1F9FF or 0x20000 <= letter <= 0x3FFFD:
        return 2
    return 1


struct Line(Movable):
    """What was typed; or `closed`: there is no more to come, or `stopped`: Ctrl+C."""

    var text: String
    var closed: Bool
    var stopped: Bool

    def __init__(out self, var text: String, closed: Bool = False, stopped: Bool = False):
        self.text = text^
        self.closed = closed
        self.stopped = stopped


struct Terminal(Movable):
    var there: Bool  # False: the input is a file or another program
    var before: List[UInt8]  # the settings to go back to, a struct termios
    var early: List[Int]  # keys pressed while an answer was written
    var lines: List[String]  # typed before

    def __init__(out self):
        self.there = external_call["isatty", Int32](Int32(0)) == 1
        self.before = List[UInt8](length=60, fill=0)
        self.early = List[Int]()
        self.lines = List[String]()
        if self.there:
            _ = external_call["tcgetattr", Int32](Int32(0), Int(self.before.unsafe_ptr()))
            var now = self.before.copy()
            now[12] &= 0xFF ^ (1 | 2 | 8)  # no signals, no whole lines, no echo
            now[1] &= 0xFF ^ 1  # Enter stays 13
            now[17 + 5] = 0  # return as soon as
            now[17 + 6] = 1  # there is one byte
            _ = external_call["tcsetattr", Int32](Int32(0), Int32(0), Int(now.unsafe_ptr()))
            _ = now^
            say("\x1b[?2004h", end="")  # marks what is pasted

    def close(mut self):
        if self.there:
            say("\x1b[?2004l", end="")
            _ = external_call["tcsetattr", Int32](Int32(0), Int32(0), Int(self.before.unsafe_ptr()))
            self.there = False

    # Keys

    def byte(self) -> Int:
        var b: List[UInt8] = [0]
        var n = external_call["__read", Int](Int32(0), Int(b.unsafe_ptr()), 1)
        return Int(b[0]) if n == 1 else CLOSED

    def key(mut self) -> Int:
        """The next letter's number, or that of a key."""
        if len(self.early):
            return self.early.pop(0)
        var first = self.byte()
        if first == ESCAPE:
            if not waiting(0, 30):
                return UNKNOWN_KEY
            var kind = self.byte()
            var code = 0
            var b = self.byte() if kind == 91 or kind == 79 else 0  # [ or O
            while 48 <= b <= 57 or b == 59:
                code = code * 10 + b - 48 if b != 59 else 1000
                b = self.byte()
            if b == 126:  # ~
                return HOME if code == 1 or code == 7 else LAST if code == 4 or code == 8 else DELETE if code == 3 else PASTE if code == 200 else PASTED if code == 201 else UNKNOWN_KEY
            return LEFT if b == 68 else RIGHT if b == 67 else UP if b == 65 else DOWN if b == 66 else HOME if b == 72 else LAST if b == 70 else UNKNOWN_KEY
        if first < 0x80:
            return first
        var bytes: List[UInt8] = [UInt8(first)]
        while letter_length(bytes, 0) == 0:
            var b = self.byte()
            if b < 0:
                return CLOSED
            bytes.append(UInt8(b))
        var n = letter_length(bytes, 0)
        return letter_at(bytes, 0, n) if n > 0 else 0xFFFD

    def stop_asked(mut self) -> Bool:
        """Whether Ctrl+C has been pressed. Other keys are kept for the next line."""
        while self.there and waiting(0, 0):
            var k = self.key()
            if k == CTRL_C:
                return True
            if k < 0:
                return False
            self.early.append(k)
        return False

    # Lines

    def ask(mut self, prompt: String) -> Line:
        say(prompt, end="")
        if not self.there:
            var bytes = List[UInt8]()
            while True:
                var b = self.byte()
                if b == CLOSED:
                    return Line(text_of(bytes), closed=len(bytes) == 0)
                if b == 10:
                    return Line(text_of(bytes))
                bytes.append(UInt8(b))
        var typed = List[Int]()  # letters
        var at = 0  # where the next one goes
        var line = len(self.lines)  # which of the earlier ones is shown; that many: the new one
        var row = 0  # of the cursor, below the prompt's
        var pasting = False
        while True:
            var k = self.key()
            if k == CLOSED or (k == 4 and len(typed) == 0):
                return Line("", closed=True)
            if k == CTRL_C:
                return Line("", stopped=True)
            if k == ENTER or k == 10:
                if not pasting:
                    at = len(typed)
                    _ = self.show(prompt, typed, at, row)
                    say("")
                    var text = as_text(typed)
                    if text and (len(self.lines) == 0 or self.lines[len(self.lines) - 1] != text):
                        self.lines.append(text)
                    return Line(text^)
                k = 10
            if k == PASTE or k == PASTED:
                pasting = k == PASTE
            elif k == LEFT:
                at = max(at - 1, 0)
            elif k == RIGHT:
                at = min(at + 1, len(typed))
            elif k == HOME or k == 1:
                at = 0
            elif k == LAST or k == 5:
                at = len(typed)
            elif k == 127 or k == 8:
                if at:
                    at -= 1
                    _ = typed.pop(at)
            elif k == DELETE or k == 4:
                if at < len(typed):
                    _ = typed.pop(at)
            elif k == 21:  # Ctrl+U, Ctrl+K, Ctrl+W
                var rest = rest_of(typed, at)
                typed = rest^
                at = 0
            elif k == 11:
                typed.shrink(at)
            elif k == 23:
                while at and typed[at - 1] == 32:
                    at -= 1
                    _ = typed.pop(at)
                while at and typed[at - 1] != 32:
                    at -= 1
                    _ = typed.pop(at)
            elif k == UP or k == DOWN:
                var next = line + (1 if k == DOWN else -1)
                if 0 <= next <= len(self.lines):
                    line = next
                    typed = as_letters(self.lines[line]) if line < len(self.lines) else List[Int]()
                    at = len(typed)
            elif (k >= 32 or k == 10 or k == 9) and k < LEFT:
                typed.insert(at, k)
                at += 1
            if not waiting(0, 0) or k == PASTED:  # many keys at once are shown together
                row = self.show(prompt, typed, at, row)

    def columns(self) -> Int:
        var size: List[Int64] = [0]  # a struct winsize: rows, columns, ...
        _ = external_call["ioctl", Int32](Int32(1), 0x5413, Int(size.unsafe_ptr()))
        var n = Int(size[0] >> 16 & 0xFFFF)
        return n if n > 4 else 80

    def show(self, prompt: String, typed: List[Int], at: Int, row: Int) -> Int:
        """Writes the line anew over itself. The cursor was `row` rows below the first; returns where it is now."""
        var wide = self.columns()
        var out = String("\r")
        if row:
            out += "\x1b[" + String(row) + "A"
        out += "\x1b[J" + prompt
        var r = 0
        var c = 0
        for p in as_letters(prompt):
            c += width(p)
        var there = (r, c)
        for i in range(len(typed) + 1):
            if i == at:
                there = (r, c)
            if i == len(typed):
                break
            var letter = 0x23CE if typed[i] == 10 else 32 if typed[i] == 9 else typed[i]  # a pasted line end is shown as ⏎
            var w = width(letter)
            if c + w > wide:
                r += 1
                c = 0
                if i == at:
                    there = (r, c)
            c += w
            out += as_text([letter])
        if c >= wide:  # the terminal goes to the next row only with the next letter
            out += "\r\n"
            r += 1
            c = 0
            if at == len(typed):
                there = (r, c)
        if r > there[0]:
            out += "\x1b[" + String(r - there[0]) + "A"
        out += "\r"
        if there[1]:
            out += "\x1b[" + String(there[1]) + "C"
        say(out, end="")
        return there[0]


def as_text(typed: List[Int]) -> String:
    var out = List[UInt8]()
    for c in typed:
        add_letter(out, c)
    return text_of(out)


def as_letters(text: String) -> List[Int]:
    var out = List[Int]()
    var s = text.as_bytes()
    var i = 0
    while i < len(s):
        var n = max(letter_length(s, i), 1)
        out.append(letter_at(s, i, n))
        i += n
    return out^


def rest_of(typed: List[Int], at: Int) -> List[Int]:
    var out = List[Int]()
    for i in range(at, len(typed)):
        out.append(typed[i])
    return out^
