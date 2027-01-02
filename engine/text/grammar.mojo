"""A grammar over bytes, made of small pieces, with those of JSON among them."""

from base.json import *

comptime ALWAYS = -1  # as `high`: as often as it likes


enum PartKind(Equatable, TrivialRegisterPassable):
    """What a piece is. The compiler says if a `match` leaves one out."""

    case one  # one byte out of a set
    case every  # all parts, one after the other
    case any  # one of the parts
    case times  # the part, `low` to `high` times; the part must not be empty
    case named  # what stands under a name, so that a form can contain itself


struct Part(Copyable, Movable):
    var kind: PartKind
    var parts: List[Int]
    var low: Int
    var high: Int
    var set: SIMD[DType.uint64, 4]  # of bytes
    var less: Int  # with `times`: the same after one of them, once it was needed

    def __init__(out self, kind: PartKind, var parts: List[Int] = [], low: Int = 0, high: Int = 0):
        self.kind = kind
        self.parts = parts^
        self.low = low
        self.high = high
        self.set = SIMD[DType.uint64, 4](0)
        self.less = -1

    def has(self, b: Int) -> Bool:
        return self.set[b >> 6] >> UInt64(b & 63) & 1 == 1


struct Grammar(Movable):
    """The pieces, by number."""

    var all: List[Part]
    var nothing: Int
    var space: Int
    var colon: Int
    var comma: Int
    var character: Int
    var string: Int
    var integer: Int
    var number: Int
    var value: Int  # any JSON value
    var object: Int  # any JSON object

    def __init__(out self):
        self.all = List[Part]()
        self.nothing = 0
        self.space = 0
        self.colon = 0
        self.comma = 0
        self.character = 0
        self.string = 0
        self.integer = 0
        self.number = 0
        self.value = 0
        self.object = 0
        self.nothing = self.every([])
        var more = self.one([(0x80, 0xBF)])  # UTF-8: the bytes after a character's first
        var digit = self.one([(48, 57)])
        var hex = self.one([(48, 57), (65, 70), (97, 102)])
        self.character = self.any([
            self.one([(0x20, 0x21), (0x23, 0x5B), (0x5D, 0x7F)]),
            self.every([self.one([(0xC2, 0xDF)]), more]),
            self.every([self.one([(0xE0, 0xE0)]), self.one([(0xA0, 0xBF)]), more]),
            self.every([self.one([(0xE1, 0xEC), (0xEE, 0xEF)]), more, more]),
            self.every([self.one([(0xED, 0xED)]), self.one([(0x80, 0x9F)]), more]),
            self.every([self.one([(0xF0, 0xF0)]), self.one([(0x90, 0xBF)]), more, more]),
            self.every([self.one([(0xF1, 0xF3)]), more, more, more]),
            self.every([self.one([(0xF4, 0xF4)]), self.one([(0x80, 0x8F)]), more, more]),
            self.every([self.text("\\"), self.any([self.text(c) for c in letters_of('"\\/bfnrt')])]),
            self.every([self.text("\\u"), hex, hex, hex, hex]),
        ])
        var one_to_nine = self.one([(49, 57)])
        self.integer = self.every([
            self.maybe(self.text("-")),
            self.any([self.text("0"), self.every([one_to_nine, self.times(digit, 0, ALWAYS)])]),
        ])
        var e = self.every([self.one([(69, 69), (101, 101)]), self.maybe(self.one([(43, 43), (45, 45)])), self.times(digit, 1, ALWAYS)])
        self.number = self.every([self.integer, self.maybe(self.every([self.text("."), self.times(digit, 1, ALWAYS)])), self.maybe(e)])
        # not without end, or a model may never stop
        self.space = self.any([self.nothing, self.text(" "), self.every([self.text("\n"), self.times(self.text(" "), 0, 40)])])
        self.colon = self.every([self.text(":"), self.space])
        self.comma = self.every([self.text(","), self.space])
        self.string = self.quoted(0, ALWAYS)
        self.value = self.add(Part(PartKind.named, [0]))
        self.object = self.inside("{", "}", self.listed(self.every([self.string, self.colon, self.value]), 0, ALWAYS))
        var anything = self.any([
            self.object,
            self.inside("[", "]", self.listed(self.value, 0, ALWAYS)),
            self.string,
            self.number,
            self.text("true"),
            self.text("false"),
            self.text("null"),
        ])
        self.all[self.value].parts[0] = anything

    # Making pieces

    def add(mut self, var p: Part) -> Int:
        self.all.append(p^)
        return len(self.all) - 1

    def one(mut self, ranges: List[Tuple[Int, Int]]) -> Int:
        var p = Part(PartKind.one)
        for r in ranges:
            for b in range(r[0], r[1] + 1):
                p.set[b >> 6] |= UInt64(1) << UInt64(b & 63)
        return self.add(p^)

    def text(mut self, s: String) -> Int:
        var parts = List[Int]()
        for b in s.as_bytes():
            parts.append(self.one([(Int(b), Int(b))]))
        return self.every(parts^)

    def every(mut self, var parts: List[Int]) -> Int:
        return self.add(Part(PartKind.every, parts^))

    def any(mut self, var parts: List[Int]) -> Int:
        return self.add(Part(PartKind.any, parts^))

    def maybe(mut self, part: Int) -> Int:
        return self.any([self.nothing, part])

    def times(mut self, part: Int, low: Int, high: Int) -> Int:
        return self.add(Part(PartKind.times, [part], low, high))

    def after_one(mut self, i: Int) -> Int:
        """A repeated piece after one of its times."""
        if self.all[i].low == 0 and self.all[i].high == ALWAYS:
            return i
        if self.all[i].less < 0:
            var p = self.all[i].copy()
            p.low = max(p.low - 1, 0)
            if p.high != ALWAYS:
                p.high -= 1
            var n = self.add(p^)
            self.all[i].less = n
        return self.all[i].less

    def endings(self) -> List[Bool]:
        """Of every piece, whether anything at all can be written that fits it. A choice out of nothing has no such text, nor has a piece
        that always contains itself."""
        var can = List[Bool](length=len(self.all), fill=False)
        var more = True
        while more:  # a piece can be made of later ones, if it has a name
            more = False
            for i in range(len(self.all)):
                if can[i]:
                    continue
                ref p = self.all[i]
                var now: Bool
                match p.kind:
                    case .one:
                        now = p.set.reduce_or() != 0
                    case .times:
                        now = p.low == 0 or (can[p.parts[0]] and (p.high == ALWAYS or p.high >= p.low))
                    case .every:
                        now = True
                        for part in p.parts:
                            now = now and can[part]
                    case .any | .named:
                        now = False
                        for part in p.parts:
                            now = now or can[part]
                can[i] = now
                more = more or now
        return can^

    def quoted(mut self, low: Int, high: Int) -> Int:
        return self.every([self.text('"'), self.times(self.character, low, high), self.text('"')])

    def inside(mut self, open: String, close: String, content: Int) -> Int:
        return self.every([self.text(open), self.space, content, self.space, self.text(close)])

    def object_with(mut self, keys: Optional[List[String]]) -> Int:
        """A JSON object with none but these keys, in any order; None: with any."""
        if not keys:
            return self.object
        var pairs = List[Int]()
        for key in keys.value():
            pairs.append(self.every([self.text(Value.of(key).json()), self.colon, self.value]))
        return self.inside("{", "}", self.listed(self.any(pairs^), 0, ALWAYS) if len(keys.value()) else self.nothing)

    def until(mut self, mark: String) -> Int:
        """Any text up to the first time that `mark` comes, and the mark."""
        var m = mark.as_bytes()
        var seen = List[Int]()  # how much of the mark has come: a piece for each
        for _ in m:
            seen.append(self.add(Part(PartKind.named, [])))
        seen.append(self.nothing)
        for n in range(len(m)):
            var to = List[List[Tuple[Int, Int]]](length=len(m) + 1, fill=[])
            for b in range(256):
                var next = 0
                for k in range(n + 1, 0, -1):  # the longest beginning of the mark that the text now ends with
                    if Int(m[k - 1]) == b and m[: k - 1] == m[n - k + 1 : n]:
                        next = k
                        break
                to[next].append((b, b))
            for next in range(len(to)):
                if len(to[next]):
                    var way = self.every([self.one(to[next]), seen[next]])
                    self.all[seen[n]].parts.append(way)
        return seen[0]

    def listed(mut self, item: Int, low: Int, high: Int) -> Int:
        """`low` to `high` of them, with commas between."""
        if high != ALWAYS and (high < low or high == 0):
            return self.nothing
        var more = self.times(self.every([self.comma, item]), max(low - 1, 0), high if high == ALWAYS else high - 1)
        var some = self.every([item, more])
        return some if low else self.maybe(some)


def letters_of(s: String) -> List[String]:
    var out = List[String]()
    for b in s.as_bytes():
        out.append(chr(Int(b)))
    return out^


def allowed(tool: Value) -> Optional[List[String]]:
    """The arguments that this tool takes, or None if it does not say that it takes no others, or nothing that makes sense."""
    var about = tool.get("function").get("parameters")
    var more = about.get("additionalProperties")
    if more.kind != Kind.BOOL or more.true() or "patternProperties" in about:
        return None
    var parts = about.get("properties")
    if parts.true() and parts.kind != Kind.OBJECT:
        return None
    var names = List[String]()
    for i in range(len(parts)):
        names.append(parts.keys[][i])
    return names^


def in_order(mut g: Grammar, items: List[Tuple[Int, Bool]], others: Int) -> Int:
    """`items`: (form, whether it must be there), then any number of `others` (-1: none); with commas between."""
    # built from the last to the first: what may follow if something came before, and if nothing did
    var after = g.times(g.every([g.comma, others]), 0, ALWAYS) if others >= 0 else g.nothing
    var begin = g.listed(others, 0, ALWAYS) if others >= 0 else g.nothing
    for i in range(len(items) - 1, -1, -1):
        var here = g.every([g.comma, items[i][0], after])
        var first = g.every([items[i][0], after])
        if items[i][1]:
            after = here
            begin = first
        else:
            after = g.any([here, after])
            begin = g.any([first, begin])
    return begin
