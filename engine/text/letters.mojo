"""Cuts a text the way a model's tokenizer has learned it, before it looks for tokens. And NFC, which writes the same letter one way only."""

from std.collections import Dict

from core.json import add_letter, letter_at, letter_length

# Kinds of letters, as in models/shared/tokens.py. 0: everything else, signs mostly
comptime UPPER = 1  # Lu, Lt
comptime LOWER = 2  # Ll
comptime BOTH = 4  # Lm, Lo: neither upper nor lower
comptime MARK = 8  # M: goes with the letter before it
comptime DIGIT = 16  # N
comptime SPACE = 32
comptime LETTER = UPPER | LOWER | BOTH


struct Letters(Movable):
    """A text as numbers of letters, and where each begins. What is no UTF-8 cannot come here: the JSON reader has replaced it."""

    var all: List[Int]
    var begins: List[Int]  # one more than letters

    def __init__(out self, s: Span[UInt8, _]):
        self.all = List[Int](capacity=len(s))
        self.begins = List[Int](capacity=len(s) + 1)
        var i = 0
        while i < len(s):
            var n = max(letter_length(s, i), 1)
            self.all.append(letter_at(s, i, n))
            self.begins.append(i)
            i += n
        self.begins.append(len(s))


struct Cutter(Movable):
    """The rules are regular expressions in the models' own files; each is written out here."""

    var kinds: List[UInt8]  # of every letter there is

    def __init__(out self, runs: Span[UInt32, _]):
        """`runs`: [first letter, kind] for every run of letters of one kind."""
        self.kinds = List[UInt8](length=0x110000, fill=0)
        for i in range(0, len(runs), 2):
            var end = Int(runs[i + 2]) if i + 2 < len(runs) else 0x110000
            for c in range(Int(runs[i]), end):
                self.kinds[c] = UInt8(runs[i + 1])

    def kind(self, t: Letters, i: Int) -> Int:
        return Int(self.kinds[t.all[i]]) if i < len(t.all) else 0

    def cut(self, t: Letters, i: Int, style: String) -> Int:
        """Where the piece that begins at letter `i` ends."""
        if style == "gpt-oss":
            return self.gpt_4o(t, i)
        if style == "qwen":
            return self.words(t, i, LETTER | MARK, 1)
        return self.words(t, i, LETTER, 3)  # as Llama 3

    def ending(self, t: Letters, i: Int) -> Int:
        """'s 't 're 've 'm 'll 'd in either case, or nothing."""
        if i + 1 >= len(t.all) or t.all[i] != 39:
            return i
        var a = t.all[i + 1] | 32 if t.all[i + 1] < 128 else 0x73 if t.all[i + 1] == 0x17F else 0
        if a == 0x73 or a == 0x74 or a == 0x6D or a == 0x64:  # s t m d
            return i + 2
        var b = t.all[i + 2] | 32 if i + 2 < len(t.all) and t.all[i + 2] < 128 else 0
        if (a == 0x72 or a == 0x76) and b == 0x65 or a == 0x6C and b == 0x6C:  # re ve ll
            return i + 3
        return i

    def is_line_end(self, t: Letters, i: Int) -> Bool:
        return i < len(t.all) and (t.all[i] == 10 or t.all[i] == 13)

    def signs_and_spaces(self, t: Letters, i: Int, not_signs: Int, slash: Bool) -> Int:
        """The rules that both have:  ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"""
        var n = len(t.all)
        var j = i + 1 if t.all[i] == 32 else i
        if j < n and self.kind(t, j) & not_signs == 0:
            while j < n and self.kind(t, j) & not_signs == 0:
                j += 1
            while self.is_line_end(t, j) or (slash and j < n and t.all[j] == 47):
                j += 1
            return j
        j = i
        var last_line = -1
        while j < n and self.kind(t, j) & SPACE:
            if self.is_line_end(t, j):
                last_line = j
            j += 1
        if last_line >= 0:
            return last_line + 1
        if j < n and j - i > 1:  # the last space belongs to the word after it
            return j - 1
        return max(j, i + 1)

    def gpt_4o(self, t: Letters, i: Int) -> Int:
        comptime UP = UPPER | BOTH | MARK
        comptime LOW = LOWER | BOTH | MARK
        var n = len(t.all)
        var first = self.kind(t, i)
        var may_lead = first & (LETTER | DIGIT) == 0 and not self.is_line_end(t, i)  # one sign or space before a word is part of it
        for small in [True, False]:  # [^\r\n\p{L}\p{N}]?UP*LOW+, and then the same with UP+LOW*
            for lead in range(1 if may_lead else 0, -1, -1):
                var from_ = i + lead
                var j = from_
                var last_low = -1
                while j < n and self.kind(t, j) & UP:
                    if self.kind(t, j) & LOW:
                        last_low = j
                    j += 1
                var up = j
                while j < n and self.kind(t, j) & LOW:
                    j += 1
                if small and j == up:  # none left for LOW+: give it the last one that is both
                    if last_low < 0:
                        continue
                    j = last_low + 1
                elif not small and up == from_:
                    continue
                return self.ending(t, j)
        if first & DIGIT:
            var j = i
            while j < min(n, i + 3) and self.kind(t, j) & DIGIT:
                j += 1
            return j
        return self.signs_and_spaces(t, i, SPACE | LETTER | DIGIT, True)

    def words(self, t: Letters, i: Int, letters: Int, digits: Int) -> Int:
        """[^\\r\\n\\p{L}\\p{N}]?letters+|\\p{N}{1,digits}, after the endings and before the signs."""
        var n = len(t.all)
        var j = self.ending(t, i)
        if j > i:
            return j
        var first = self.kind(t, i)
        var may_lead = first & (LETTER | DIGIT) == 0 and not self.is_line_end(t, i)
        for lead in range(1 if may_lead else 0, -1, -1):
            j = i + lead
            while j < n and self.kind(t, j) & letters:
                j += 1
            if j > i + lead:
                return j
        if first & DIGIT:
            j = i
            while j < min(n, i + digits) and self.kind(t, j) & DIGIT:
                j += 1
            return j
        return self.signs_and_spaces(t, i, SPACE | letters | DIGIT, False)


# NFC, as in chapter 3.11 of the Unicode standard. Korean syllables follow a rule, all others come from tables

comptime S = 0xAC00
comptime L = 0x1100
comptime V = 0x1161
comptime T = 0x11A7


struct Composer(Movable):
    var parts: Dict[Int, Int]  # letter -> its two parts in one number, the second may be 0
    var wholes: Dict[Int, Int]  # two parts -> letter
    var classes: Dict[Int, Int]  # marks -> the class that says in what order they come

    def __init__(out self, parts: Span[UInt32, _], wholes: Span[UInt32, _], classes: Span[UInt32, _]):
        self.parts = Dict[Int, Int]()
        self.wholes = Dict[Int, Int]()
        self.classes = Dict[Int, Int]()
        for i in range(0, len(parts), 3):
            self.parts[Int(parts[i])] = Int(parts[i + 1]) << 32 | Int(parts[i + 2])
        for i in range(0, len(wholes), 3):
            self.wholes[Int(wholes[i]) << 32 | Int(wholes[i + 1])] = Int(wholes[i + 2])
        for i in range(0, len(classes), 2):
            self.classes[Int(classes[i])] = Int(classes[i + 1])

    def take_apart(self, c: Int, mut out: List[Int]):
        if S <= c < S + 11172:
            out.append(L + (c - S) // 588)
            out.append(V + (c - S) % 588 // 28)
            if (c - S) % 28:
                out.append(T + (c - S) % 28)
            return
        var both = self.parts.get(c, 0)
        if both == 0:
            out.append(c)
            return
        self.take_apart(both >> 32, out)
        if both & 0xFFFFFFFF:
            self.take_apart(both & 0xFFFFFFFF, out)

    def together(self, a: Int, b: Int) -> Int:
        """The letter that two make, or 0."""
        if L <= a < L + 19 and V <= b < V + 21:
            return S + ((a - L) * 21 + b - V) * 28
        if S <= a < S + 11172 and (a - S) % 28 == 0 and T < b < T + 28:
            return a + b - T
        return self.wholes.get(a << 32 | b, 0)

    def nfc(self, s: Span[UInt8, _]) -> List[UInt8]:
        var plain = True
        for b in s:
            plain = plain and b < 0xCC  # below U+0300 every letter stays as it is
        if plain:
            return List[UInt8](s)
        var t = Letters(s)
        var apart = List[Int]()
        for c in t.all:
            self.take_apart(c, apart)
        var classes = List[Int]()
        for c in apart:
            classes.append(self.classes.get(c, 0) if c >= 0x300 else 0)
        for i in range(1, len(apart)):  # marks in the order of their classes; they are few
            var j = i
            while j and classes[j] and classes[j - 1] > classes[j]:
                apart.swap_elements(j, j - 1)
                classes.swap_elements(j, j - 1)
                j -= 1
        var made = List[Int]()
        var base = -1  # the last letter that is no mark
        var last = 0  # the class of what came after it and stayed
        for i in range(len(apart)):
            if base >= 0 and (last < classes[i] or (last == 0 and len(made) - 1 == base)):
                var whole = self.together(made[base], apart[i])
                if whole:
                    made[base] = whole
                    continue
            if classes[i] == 0:
                base = len(made)
            last = classes[i]
            made.append(apart[i])
        var out = List[UInt8](capacity=len(s))
        for c in made:
            add_letter(out, c)
        return out^
