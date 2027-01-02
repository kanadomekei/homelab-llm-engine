"""JSON."""

from std.memory import ArcPointer

comptime DEEPEST = 200  # lists in lists


@fieldwise_init
struct Kind(Equatable, TrivialRegisterPassable):
    """What a value is."""

    var number: Int

    comptime NONE = Self(0)
    comptime BOOL = Self(1)
    comptime INT = Self(2)
    comptime REAL = Self(3)
    comptime TEXT = Self(4)
    comptime LIST = Self(5)
    comptime OBJECT = Self(6)
    comptime MISSING = Self(7)  # what an object has under a name that is not there

    def counts(self) -> Bool:
        """Whether it is a number, as Python sees it."""
        return self == Self.BOOL or self == Self.INT or self == Self.REAL

    def holds(self) -> Bool:
        """Whether there are other values in it."""
        return self == Self.LIST or self == Self.OBJECT


struct Value(Copyable, Equatable, Movable, Sized):
    """One value of any kind. Copies of a list or an object share its content."""

    var kind: Kind
    var number: Int  # also 0 or 1 for Kind.BOOL
    var text: String  # also a Kind.REAL as it was written, so that it is handed on unchanged
    var items: ArcPointer[List[Value]]
    var keys: ArcPointer[List[String]]  # of an object, in their order

    def __init__(out self, kind: Kind = Kind.NONE, number: Int = 0, var text: String = ""):
        self.kind = kind
        self.number = number
        self.text = text^
        self.items = ArcPointer(List[Value]())
        self.keys = ArcPointer(List[String]())

    @staticmethod
    def of(var text: String) -> Value:
        return Value(Kind.TEXT, 0, text^)

    @staticmethod
    def of(number: Int) -> Value:
        return Value(Kind.INT, number)

    @staticmethod
    def of(yes: Bool) -> Value:
        return Value(Kind.BOOL, Int(yes))

    @staticmethod
    def of(var items: List[Value]) -> Value:
        var v = Value(Kind.LIST)
        v.items[] = items^
        return v^

    @staticmethod
    def real(x: Float64) -> Value:
        return Value(Kind.REAL, 0, String(x))

    # Looking inside

    def __len__(self) -> Int:
        return len(self.items[])

    def __getitem__(self, i: Int) -> Value:
        return self.items[][i].copy()

    def place(self, name: String) -> Int:
        """Where a key is, or -1."""
        if self.kind == Kind.OBJECT:
            ref keys = self.keys[]
            for i in range(len(keys)):
                if keys[i] == name:
                    return i
        return -1

    def get(self, name: String) -> Value:
        """What stands under a key, or MISSING."""
        var i = self.place(name)
        return self.items[][i].copy() if i >= 0 else Value(Kind.MISSING)

    def __getitem__(self, name: String) raises -> Value:
        var i = self.place(name)
        if i < 0:
            raise Error("there is no ", name)
        return self.items[][i].copy()

    def __contains__(self, name: String) -> Bool:
        return self.place(name) >= 0

    def exists(self) -> Bool:
        """Not null, and not missing."""
        return self.kind != Kind.NONE and self.kind != Kind.MISSING

    def as_float(self) raises -> Float64:
        return atof(self.text) if self.kind == Kind.REAL else Float64(self.number)

    def true(self) -> Bool:
        """As Python sees it."""
        if self.kind == Kind.TEXT:
            return self.text.byte_length() > 0
        if self.kind.holds():
            return len(self.items[]) > 0
        if self.kind == Kind.REAL:
            try:
                return atof(self.text) != 0
            except:
                return True
        return self.number != 0

    def __eq__(self, other: Value) -> Bool:
        if self.kind != other.kind:
            if self.kind.counts() and other.kind.counts():
                try:
                    return self.as_float() == other.as_float()
                except:
                    return False
            return False
        if self.kind == Kind.TEXT or self.kind == Kind.REAL:
            return self.text == other.text
        if self.kind.holds():
            if len(self) != len(other):
                return False
            for i in range(len(self)):
                if self.kind == Kind.OBJECT:
                    if self.keys[][i] not in other or not (self.items[][i] == other.get(self.keys[][i])):
                        return False
                elif not (self.items[][i] == other.items[][i]):
                    return False
            return True
        return self.number == other.number

    def __ne__(self, other: Value) -> Bool:
        return not self == other

    # Changing

    def append(mut self, var v: Value):
        self.items[].append(v^)

    def put(mut self, var name: String, var v: Value):
        """Under a new key at the end, or in the place of what the key has."""
        var i = self.place(name)
        if i >= 0:
            self.items[][i] = v^
        else:
            self.keys[].append(name^)
            self.items[].append(v^)

    def put(mut self, var name: String, var text: String):
        self.put(name^, Value.of(text^))

    def put(mut self, var name: String, number: Int):
        self.put(name^, Value.of(number))

    def own(self) -> Value:
        """A copy that shares nothing with this one but what lies deeper."""
        var v = Value(self.kind, self.number, self.text)
        v.items[] = self.items[].copy()
        v.keys[] = self.keys[].copy()
        return v^

    # Writing

    def write_json(self, mut out: String):
        """As Python's json.dumps(value, ensure_ascii=False)."""
        if self.kind == Kind.TEXT:
            quote(self.text, out)
        elif self.kind == Kind.INT:
            out += String(self.number)
        elif self.kind == Kind.REAL:
            out += self.text
        elif self.kind == Kind.BOOL:
            out += "true" if self.number else "false"
        elif self.kind.holds():
            out += "[" if self.kind == Kind.LIST else "{"
            for i in range(len(self)):
                if i:
                    out += ", "
                if self.kind == Kind.OBJECT:
                    quote(self.keys[][i], out)
                    out += ": "
                self.items[][i].write_json(out)
            out += "]" if self.kind == Kind.LIST else "}"
        else:
            out += "null"

    def json(self) -> String:
        var out = String()
        self.write_json(out)
        return out^


def numbers_of(v: Value) -> List[Int]:
    """A list of whole numbers."""
    var out = List[Int]()
    for i in range(len(v)):
        out.append(v[i].number)
    return out^


def new_object() -> Value:
    return Value(Kind.OBJECT)


def new_list() -> Value:
    return Value(Kind.LIST)


def quote(text: String, mut out: String):
    var bytes = text.as_bytes()
    var made = List[UInt8](capacity=len(bytes) + 2)
    comptime HEX = "0123456789abcdef"
    made.append(34)
    for b in bytes:
        if b >= 32 and b != 34 and b != 92:
            made.append(b)
            continue
        made.append(92)
        if b == 34 or b == 92:
            made.append(b)
        elif b == 10:
            made.append(110)
        elif b == 13:
            made.append(114)
        elif b == 9:
            made.append(116)
        elif b == 8:
            made.append(98)
        elif b == 12:
            made.append(102)
        else:
            var hex = HEX.as_bytes()
            made.extend([117, 48, 48, hex[Int(b >> 4)], hex[Int(b & 15)]])
    made.append(34)
    out += text_of(made)


# Bytes and letters


def is_blank(b: UInt8) -> Bool:
    return b == 32 or 9 <= b <= 10 or b == 13


def text_of(bytes: Span[UInt8, _]) -> String:
    """Bytes that are known to be UTF-8."""
    return String(StringSpan(unsafe_from_utf8=bytes))


def add_letter(mut to: List[UInt8], letter: Int):
    """A letter's number as UTF-8."""
    if letter < 0x80:
        to.append(UInt8(letter))
    elif letter < 0x800:
        to.extend([UInt8(0xC0 | letter >> 6), UInt8(0x80 | letter & 63)])
    elif letter < 0x10000:
        to.extend([UInt8(0xE0 | letter >> 12), UInt8(0x80 | (letter >> 6) & 63), UInt8(0x80 | letter & 63)])
    else:
        to.extend([UInt8(0xF0 | letter >> 18), UInt8(0x80 | (letter >> 12) & 63), UInt8(0x80 | (letter >> 6) & 63), UInt8(0x80 | letter & 63)])


def letter_length(bytes: Span[UInt8, _], at: Int) -> Int:
    """How many bytes the letter at `at` has; 0 if the text ends in the middle of it, and less than 0 if
    this is no letter: minus the bytes that could have been the beginning of one."""
    var a = Int(bytes[at])
    if a < 0x80:
        return 1
    var n = 2 if 0xC2 <= a <= 0xDF else 3 if 0xE0 <= a <= 0xEF else 4 if 0xF0 <= a <= 0xF4 else -1
    for i in range(1, n):
        if at + i >= len(bytes):
            return 0
        var b = Int(bytes[at + i])
        var low = 0x80
        var high = 0xBF
        if i == 1:
            low = 0xA0 if a == 0xE0 else 0x90 if a == 0xF0 else 0x80
            high = 0x9F if a == 0xED else 0x8F if a == 0xF4 else 0xBF
        if not low <= b <= high:
            return -i
    return n


def letter_at(bytes: Span[UInt8, _], at: Int, n: Int) -> Int:
    """The number of a letter of `n` bytes."""
    if n == 1:
        return Int(bytes[at])
    var out = Int(bytes[at]) & (0xFF >> (n + 1))
    for i in range(1, n):
        out = out << 6 | (Int(bytes[at + i]) & 63)
    return out


def readable(bytes: Span[UInt8, _]) -> String:
    """Any bytes as a text; what is no letter becomes U+FFFD."""
    var out = List[UInt8](capacity=len(bytes))
    var at = 0
    while at < len(bytes):
        var n = letter_length(bytes, at)
        if n > 0:
            out.extend(bytes[at : at + n])
            at += n
        else:
            add_letter(out, 0xFFFD)
            at = len(bytes) if n == 0 else at - n
    return text_of(out)


# Reading


def parse(text: String) raises -> Value:
    var r = Reader(text.as_bytes())
    var v = r.value(0)
    r.skip()
    if r.at != len(r.s):
        raise Error("there is more after the JSON value")
    return v^


struct Reader[origin: ImmOrigin]:
    var s: Span[UInt8, Self.origin]
    var at: Int

    def __init__(out self, s: Span[UInt8, Self.origin]):
        self.s = s
        self.at = 0

    def skip(mut self):
        while self.at < len(self.s) and is_blank(self.s[self.at]):
            self.at += 1

    def next(mut self) raises -> UInt8:
        if self.at >= len(self.s):
            raise Error("the JSON text ends too early")
        self.at += 1
        return self.s[self.at - 1]

    def word(mut self, w: String) raises:
        for b in w.as_bytes():
            if self.next() != b:
                raise Error("not JSON at byte ", self.at - 1)

    def value(mut self, depth: Int) raises -> Value:
        self.skip()
        if depth > DEEPEST:
            raise Error("the JSON value is too deep")
        var c = self.next()
        if c == 34:
            return Value.of(self.string())
        if c == 123 or c == 91:
            var v = Value(Kind.OBJECT if c == 123 else Kind.LIST)
            var close = c + 2
            self.skip()
            if self.at < len(self.s) and self.s[self.at] == close:
                self.at += 1
                return v^
            while True:
                if c == 123:
                    self.skip()
                    if self.next() != 34:
                        raise Error("a key expected at byte ", self.at - 1)
                    var name = self.string()
                    self.skip()
                    if self.next() != 58:
                        raise Error("a colon expected at byte ", self.at - 1)
                    var one = self.value(depth + 1)
                    v.put(name^, one^)
                else:
                    v.append(self.value(depth + 1))
                self.skip()
                var after = self.next()
                if after == close:
                    return v^
                if after != 44:
                    raise Error("a comma expected at byte ", self.at - 1)
        if c == 116:
            self.word("rue")
            return Value.of(True)
        if c == 102:
            self.word("alse")
            return Value.of(False)
        if c == 110:
            self.word("ull")
            return Value()
        self.at -= 1
        return self.a_number()

    def digits(mut self) raises:
        var from_ = self.at
        while self.at < len(self.s) and 48 <= self.s[self.at] <= 57:
            self.at += 1
        if self.at == from_:
            raise Error("not JSON at byte ", from_)

    def a_number(mut self) raises -> Value:
        var from_ = self.at
        if self.s[self.at] == 45:
            self.at += 1
        var first = self.at
        self.digits()
        if self.s[first] == 48 and self.at > first + 1:
            raise Error("a number begins with 0 at byte ", first)
        var n = self.at - first
        # 64 bits and a sign. Texts of the same length have the order of their numbers
        var whole = n < 19 or (n == 19 and text_of(self.s[first : self.at]) <= ("9223372036854775808" if first > from_ else "9223372036854775807"))
        if self.at < len(self.s) and self.s[self.at] == 46:
            whole = False
            self.at += 1
            self.digits()
        if self.at < len(self.s) and self.s[self.at] | 32 == 101:
            whole = False
            self.at += 1
            if self.at < len(self.s) and (self.s[self.at] == 43 or self.s[self.at] == 45):
                self.at += 1
            self.digits()
        var text = text_of(self.s[from_ : self.at])
        return Value.of(atol(text)) if whole else Value(Kind.REAL, 0, text^)

    def hex(mut self) raises -> Int:
        var out = 0
        for _ in range(4):
            var c = Int(self.next())
            var d = c - 48 if 48 <= c <= 57 else (c | 32) - 87 if 97 <= (c | 32) <= 102 else -1
            if d < 0:
                raise Error("four hexadecimal digits expected at byte ", self.at - 1)
            out = out << 4 | d
        return out

    def string(mut self) raises -> String:
        """The rest of a text whose first quote has been read."""
        var from_ = self.at
        while self.at < len(self.s) and self.s[self.at] != 34 and self.s[self.at] != 92 and self.s[self.at] >= 32:
            self.at += 1
        if self.at < len(self.s) and self.s[self.at] == 34:  # nearly always: nothing in it needs a change
            self.at += 1
            return readable(self.s[from_ : self.at - 1])
        var out = List[UInt8](self.s[from_ : self.at])
        while True:
            var c = self.next()
            if c == 34:
                return readable(out)
            if c < 32:
                raise Error("a control character in a text at byte ", self.at - 1)
            if c != 92:
                out.append(c)
                continue
            c = self.next()
            if c == 117:
                var a = self.hex()
                if 0xD800 <= a < 0xDC00 and self.at + 1 < len(self.s) and self.s[self.at] == 92 and self.s[self.at + 1] == 117:
                    var back = self.at
                    self.at += 2
                    var b = self.hex()
                    if 0xDC00 <= b < 0xE000:
                        a = 0x10000 + ((a - 0xD800) << 10) + b - 0xDC00
                    else:
                        self.at = back
                add_letter(out, 0xFFFD if 0xD800 <= a < 0xE000 else a)
                continue
            var i = String("\"\\/bfnrt").find(chr(Int(c)))
            if not i:
                raise Error("an unknown escape at byte ", self.at - 1)
            out.append("\"\\/\x08\x0c\n\r\t".as_bytes()[i.value()])
