"""Turns a regular expression, as JSON schemas have them (`pattern`), into a grammar: what JavaScript knows, without looking ahead or back
and without repeating what a group has found.
"""

from base.json import letter_at, letter_length
from text.grammar import ALWAYS, Grammar
from text.ranges import LAST_LETTER, LetterRanges

comptime MOST = 1000  # times that something may be asked for, else the grammar gets too large
comptime DEEPEST_GROUP = 50


def pattern(mut g: Grammar, text: String) raises -> Int:
    """A JSON string in which the pattern can be found."""
    var r = Pattern(text)
    var made = r.choice(g, 0)
    if r.at < len(r.s):
        raise r.wrong("a ')' without its '('")
    return g.every([g.text('"'), made, g.text('"')])


struct Pattern(Movable):
    var s: List[Int]  # its letters
    var at: Int

    def __init__(out self, text: String):
        self.s = List[Int]()
        self.at = 0
        var bytes = text.as_bytes()
        var i = 0
        while i < len(bytes):
            var n = letter_length(bytes, i)
            self.s.append(letter_at(bytes, i, n))
            i += n

    def wrong(self, why: String) -> Error:
        return Error("the schema's 'pattern' cannot be used: ", why)

    def comes(self, c: String) -> Bool:
        return self.at < len(self.s) and self.s[self.at] == Int(c.as_bytes()[0])

    def takes(mut self, c: String) -> Bool:
        var here = self.comes(c)
        self.at += Int(here)
        return here

    def next(mut self) raises -> Int:
        if self.at == len(self.s):
            raise self.wrong("it ends too early")
        self.at += 1
        return self.s[self.at - 1]

    def choice(mut self, mut g: Grammar, depth: Int) raises -> Int:
        """Up to a ')' or the end: parts with | between. Of the whole pattern, each may be anywhere in the text if it has no ^ or $."""
        if depth > DEEPEST_GROUP:
            raise self.wrong("it has too many groups in each other")
        var all = List[Int]()
        while True:
            var parts = List[Int]()
            var any_ = g.times(g.character, 0, ALWAYS)
            if not self.takes("^") and depth == 0:
                parts.append(any_)
            elif depth and self.at and self.s[self.at - 1] == ord("^"):
                raise self.wrong("a '^' that is not at its beginning")
            var ended = False
            while self.at < len(self.s) and not self.comes("|") and not self.comes(")"):
                if self.takes("$"):
                    if depth or not (self.at == len(self.s) or self.comes("|")):
                        raise self.wrong("a '$' that is not at its end")
                    ended = True
                    break
                parts.append(self.repeated(g, depth))
            if depth == 0 and not ended:
                parts.append(any_)
            all.append(g.every(parts^))
            if not self.takes("|"):
                return g.any(all^)

    def repeated(mut self, mut g: Grammar, depth: Int) raises -> Int:
        var one = self.one(g, depth)
        var low = 1
        var high = 1
        if self.takes("*"):
            low, high = 0, ALWAYS
        elif self.takes("+"):
            high = ALWAYS
        elif self.takes("?"):
            low = 0
        elif self.comes("{") and self.at + 1 < len(self.s) and is_digit(self.s[self.at + 1]):
            self.at += 1
            low = self.count()
            high = low
            if self.takes(","):
                high = ALWAYS if self.comes("}") else self.count()
            if not self.takes("}") or (high != ALWAYS and high < low):
                raise self.wrong("a '{' without a number of times")
        else:
            return one
        _ = self.takes("?")  # as few as possible: the same texts
        if self.comes("*") or self.comes("+") or self.comes("?"):
            raise self.wrong("nothing to repeat")
        return g.times(one, low, high) if high != 0 else g.nothing

    def count(mut self) raises -> Int:
        var n = 0
        if self.at == len(self.s) or not is_digit(self.s[self.at]):
            raise self.wrong("a '{' without a number of times")
        while self.at < len(self.s) and is_digit(self.s[self.at]):
            n = 10 * n + self.s[self.at] - 48
            self.at += 1
            if n > MOST:
                raise self.wrong(String("more than ", MOST, " times"))
        return n

    def one(mut self, mut g: Grammar, depth: Int) raises -> Int:
        """A letter, a set of them, or a group."""
        var c = self.next()
        if c == ord("("):
            if self.takes("?"):
                if self.takes("<"):  # a name
                    if self.comes("=") or self.comes("!"):
                        raise self.wrong("looking back is not supported")
                    while self.next() != ord(">"):
                        pass
                elif not self.takes(":"):
                    raise self.wrong("looking ahead is not supported")
            var inside = self.choice(g, depth + 1)
            if not self.takes(")"):
                raise self.wrong("a '(' without its ')'")
            return inside
        if c == ord("."):
            return LetterRanges([(10, 10), (13, 13), (0x2028, 0x2029)]).others().written(g)
        if c == ord("["):
            return self.set().written(g)
        if c == ord("\\"):
            return self.escaped(in_set=False).written(g)
        if c == ord("*") or c == ord("+") or c == ord("?"):
            raise self.wrong("nothing to repeat")
        if c == ord("^"):
            raise self.wrong("a '^' that is not at its beginning")
        return LetterRanges([(c, c)]).written(g)

    def set(mut self) raises -> LetterRanges:
        """After a '['."""
        var others = self.takes("^")
        var out = LetterRanges()
        while not self.takes("]"):
            var first = self.member()
            if self.comes("-") and self.at + 1 < len(self.s) and self.s[self.at + 1] != ord("]"):
                self.at += 1
                var last = self.member()
                if not is_one(first) or not is_one(last) or last.ranges[0][0] < first.ranges[0][0]:
                    raise self.wrong("a range in '[]' that has no beginning or no end")
                first = LetterRanges([(first.ranges[0][0], last.ranges[0][0])])
            out.add(first)
        return out.others() if others else out^

    def member(mut self) raises -> LetterRanges:
        var c = self.next()
        return self.escaped(in_set=True) if c == ord("\\") else LetterRanges([(c, c)])

    def escaped(mut self, in_set: Bool) raises -> LetterRanges:
        """After a backslash."""
        var c = self.next()
        var name = chr(c)
        if name == "d" or name == "D":
            var out = LetterRanges([(48, 57)])
            return out.others() if name == "D" else out^
        if name == "w" or name == "W":
            var out = LetterRanges([(48, 57), (65, 90), (95, 95), (97, 122)])
            return out.others() if name == "W" else out^
        if name == "s" or name == "S":
            var out = LetterRanges([(9, 13), (32, 32), (160, 160), (0x1680, 0x1680), (0x2000, 0x200A), (0x2028, 0x2029), (0x202F, 0x202F), (0x205F, 0x205F), (0x3000, 0x3000), (0xFEFF, 0xFEFF)])
            return out.others() if name == "S" else out^
        for pair in [("t", 9), ("n", 10), ("v", 11), ("f", 12), ("r", 13)]:
            if name == pair[0]:
                return LetterRanges([(pair[1], pair[1])])
        if name == "b" and in_set:
            return LetterRanges([(8, 8)])
        if name == "x" or name == "u":
            var n = 0
            for _ in range(2 if name == "x" else 4):
                var digit = String("0123456789abcdef").find(chr(self.next()).lower())
                if not digit:
                    raise self.wrong(String("a '\\", name, "' without a number"))
                n = 16 * n + digit.value()
            return LetterRanges([(n, n)])
        if is_digit(c) or 65 <= c <= 90 or 97 <= c <= 122:
            raise self.wrong(String("'\\", name, "' is not supported"))
        return LetterRanges([(c, c)])


def is_digit(c: Int) -> Bool:
    return 48 <= c <= 57


def is_one(l: LetterRanges) -> Bool:
    return len(l.ranges) == 1 and l.ranges[0][0] == l.ranges[0][1]
