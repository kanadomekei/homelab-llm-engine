"""Pieces of a grammar for ranges: of numbers as they are written, digit by digit, and of letters inside a JSON string, byte by byte."""

from base.json import add_letter
from text.grammar import ALWAYS, Grammar

comptime LAST_LETTER = 0x10FFFF
comptime ZERO = 48
comptime NINE = 57


def span(mut g: Grammar, low: List[Int], high: List[Int], least: Int, most: Int, at: Int = 0) -> Int:
    """Every text from `low` to `high`, which are equally long. From its second byte on a text has any from `least` to `most`."""

    def rest(mut g: Grammar, b: List[Int], end: Int) {imm} -> Bool:
        for i in range(at + 1, len(b)):
            if b[i] != end:
                return False
        return True

    if at == len(low):
        return g.nothing
    var left = len(low) - at - 1
    var a = low[at]
    var b = high[at]
    var all = List[Int]()
    if a == b and not (rest(g, low, least) and rest(g, high, most)):
        return g.every([g.one([(a, a)]), span(g, low, high, least, most, at + 1)])
    if not rest(g, low, least):  # the first byte of `low`, and what is not below the others
        all.append(g.every([g.one([(a, a)]), span(g, low, List[Int](length=len(low), fill=most), least, most, at + 1)]))
        a += 1
    if not rest(g, high, most):
        all.append(g.every([g.one([(b, b)]), span(g, List[Int](length=len(low), fill=least), high, least, most, at + 1)]))
        b -= 1
    if a <= b:
        var any_ = g.one([(least, most)])
        var parts: List[Int] = [g.one([(a, b)])]
        for _ in range(left):
            parts.append(any_)
        all.append(g.every(parts^))
    return g.any(all^)


# Numbers


struct Bounds(Copyable, Movable):
    """What a schema says of a number. Only whole numbers can be bounds."""

    var low: Optional[Int]
    var high: Optional[Int]
    var over: Bool  # `low` itself is too little
    var under: Bool  # `high` itself is too much

    def __init__(out self, low: Optional[Int], high: Optional[Int], over: Bool, under: Bool):
        self.low = low
        self.high = high
        self.over = over
        self.under = under


def digits(n: Int) -> List[Int]:
    return [Int(b) for b in String(n).as_bytes()]


def from_zero(mut g: Grammar, low: Int, high: Optional[Int]) -> Int:
    """The whole numbers from `low`, which is not negative, to `high`. A choice out of nothing, if there are none."""
    var all = List[Int]()
    var first = digits(low)
    var last = digits(high.value()) if high else first.copy()
    if not high or high.value() >= low:
        for n in range(len(first), len(last) + 1):
            var least = List[Int](length=n, fill=ZERO)
            least[0] = ZERO + 1
            var a = first.copy() if n == len(first) else least^
            var b = last.copy() if high and n == len(last) else List[Int](length=n, fill=NINE)
            all.append(span(g, a, b, ZERO, NINE))
        if not high:
            all.append(g.every([g.one([(ZERO + 1, NINE)]), g.times(g.one([(ZERO, NINE)]), len(first), ALWAYS)]))
    return g.any(all^)


def whole_numbers(mut g: Grammar, bounds: Bounds) -> Int:
    var low = bounds.low
    var high = bounds.high
    if low and bounds.over:
        low = low.value() + 1
    if high and bounds.under:
        high = high.value() - 1
    var all = List[Int]()
    if not high or high.value() >= 0:
        all.append(from_zero(g, max(low.value(), 0) if low else 0, high))
    if not low or low.value() < 0:
        var least = max(-high.value(), 1) if high else 1
        all.append(g.every([g.text("-"), from_zero(g, least, Optional[Int](-low.value()) if low else None)]))
    return g.any(all^)


def numbers(mut g: Grammar, bounds: Bounds) -> Int:
    """Numbers with or without a point, and without an exponent."""
    var all = List[Int]()
    var low = bounds.low
    var high = bounds.high
    if not high or high.value() >= 0:
        var from_ = max(low.value(), 0) if low else 0
        all.append(sizes(g, from_, high, bounds.over and low.value() >= 0, bounds.under))
    if not low or low.value() < 0:  # the same with the ends changed. 0 itself has no sign
        var from_ = max(-high.value(), 0) if high else 0
        var over = from_ == 0 or bounds.under
        all.append(g.every([g.text("-"), sizes(g, from_, Optional[Int](-low.value()) if low else None, over, bounds.over)]))
    return g.any(all^)


def sizes(mut g: Grammar, low: Int, high: Optional[Int], over: Bool, under: Bool) -> Int:
    """Numbers from `low`, which is not negative, to `high`."""
    var digit = g.one([(ZERO, NINE)])
    var zeros = g.times(g.text("0"), 0, ALWAYS)
    var nothing_more = g.maybe(g.every([g.text(".0"), zeros]))
    if high and high.value() == low:
        return g.any([]) if over or under else g.every([g.text(String(low)), nothing_more])
    var all = List[Int]()
    var from_ = low
    if over:  # `low` with something behind the point that is not only zeros
        all.append(g.every([g.text(String(low, ".")), zeros, g.one([(ZERO + 1, NINE)]), g.times(digit, 0, ALWAYS)]))
        from_ += 1
    var part = g.maybe(g.every([g.text("."), g.times(digit, 1, ALWAYS)]))
    var to = Optional[Int](high.value() - 1) if high else None
    all.append(g.every([from_zero(g, from_, to), part]))
    if high and not under and high.value() >= from_:
        all.append(g.every([g.text(String(high.value())), nothing_more]))
    return g.any(all^)


# Letters


struct LetterRanges(Copyable, Movable):
    """A set of letters, as ranges of their numbers in Unicode."""

    var ranges: List[Tuple[Int, Int]]

    def __init__(out self, var ranges: List[Tuple[Int, Int]] = []):
        self.ranges = ranges^

    def add(mut self, other: LetterRanges):
        self.ranges.extend(Span(other.ranges))

    def others(self) -> LetterRanges:
        """All that are not in it."""
        var out = LetterRanges()
        var next = 0
        while next <= LAST_LETTER:
            var end = LAST_LETTER  # of the gap that begins here
            var inside = -1
            for r in self.ranges:
                if r[0] <= next <= r[1]:
                    inside = max(inside, r[1])
                elif r[0] > next:
                    end = min(end, r[0] - 1)
            if inside >= 0:
                next = inside + 1
                continue
            out.ranges.append((next, end))
            next = end + 1
        return out^

    def written(self, mut g: Grammar) -> Int:
        """One of them, as it stands in a JSON string."""
        var all = List[Int]()
        var plain = List[Tuple[Int, Int]]()
        for c in range(128):
            var here = False
            for r in self.ranges:
                here = here or r[0] <= c <= r[1]
            if not here:
                continue
            if c >= 32 and c != 34 and c != 92:
                plain.append((c, c))
                continue
            for pair in [(8, "b"), (9, "t"), (10, "n"), (12, "f"), (13, "r"), (34, '"'), (92, "\\")]:  # the other ones below 32 are never written
                if pair[0] == c:
                    all.append(g.text(String("\\", pair[1])))
        if len(plain):
            all.append(g.one(plain))
        for block in [(0x80, 0x7FF), (0x800, 0xD7FF), (0xE000, 0xFFFF), (0x10000, LAST_LETTER)]:  # as many bytes each
            for r in self.ranges:
                var low = max(r[0], block[0])
                var high = min(r[1], block[1])
                if low <= high:
                    all.append(span(g, bytes_of(low), bytes_of(high), 0x80, 0xBF))
        return g.any(all^)


def bytes_of(letter: Int) -> List[Int]:
    var out = List[UInt8]()
    add_letter(out, letter)
    return [Int(b) for b in out]
