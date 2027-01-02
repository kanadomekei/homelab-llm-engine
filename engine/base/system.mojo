"""What the engine asks of Linux: files, memory, time and settings.

What only a call needs is handed over as a pointer or a span, which know whose memory that is: it stays until the call is over. An address as a
whole number does not know it, and is for what stays longer anyway."""

from std.ffi import external_call
from std.sys import size_of
from std.time import perf_counter_ns

comptime Bytes = Pointer[UInt8, MutUntrackedOrigin]
comptime PAGE = 4096
comptime MIB = 1 << 20
comptime NUMBER = 4  # bytes of a float32, and of an Int32


def at(address: Int) -> Bytes:
    return Bytes(unsafe_from_address=address)


def peek[T: DType](address: Int, i: Int = 0) -> Scalar[T]:
    return Pointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i]


def zero(text: String) -> List[UInt8]:
    """The text as C wants it. Hand over its `unsafe_ptr()` and not that as an Int: Mojo frees values after their last use."""
    var out = List[UInt8](text.as_bytes())
    out.append(0)
    return out^


def seconds() -> Float64:
    return Float64(perf_counter_ns()) / 1e9


def tenths(x: Float64) -> Float64:
    return Float64(Int(x * 10 + 0.5)) / 10


def available_ram() -> Int:
    """What programs can still take, in bytes; 0 if Linux does not say it."""
    try:
        for line in read_text("/proc/meminfo").split("\n"):
            if line.startswith("MemAvailable:"):
                return atol(String(line).split(":")[1].replace("kB", "").strip()) << 10
    except:
        pass
    return 0


# Files


struct File(Movable):
    """A file to read from any place, also by several threads at once."""

    var fd: Int32
    var direct: Bool  # past the system's own copy in RAM, which a file of 20 GB would fill

    def __init__(out self, path: String, direct: Bool = False) raises:
        var z = zero(path)
        self.fd = external_call["open64", Int32](z.unsafe_ptr(), Int32(0x4000 if direct else 0), Int32(0))
        self.direct = direct and self.fd >= 0
        if direct and self.fd < 0:  # not every file system can
            self.fd = external_call["open64", Int32](z.unsafe_ptr(), Int32(0), Int32(0))
        if self.fd < 0:
            raise Error("cannot open ", path)

    def __deinit__(deinit self):
        _ = external_call["close", Int32](self.fd)

    def size(self) -> Int:
        return external_call["lseek", Int](self.fd, 0, Int32(2))

    def read[T: DType, o: MutOrigin](self, into: Span[Scalar[T], o], place: Int) -> Bool:
        """Whether `into` is now full of what the file has from its byte `place` on."""
        var n = len(into) * size_of[Scalar[T]]()
        var to = into.unsafe_ptr().unsafe_bitcast[UInt8]()
        var got = 0
        while got < n:
            var more = external_call["pread64", Int](self.fd, to.unsafe_offset(got), n - got, place + got)
            if more <= 0:
                return False
            got += more
        return True

    def read_near(self, room: Int, n: Int, place: Int) -> Int:
        """Reads into `room`, which begins at a page and has two pages more than `n`. Returns where the bytes are, or 0."""
        if not self.direct:
            return room if self.read(Span(unsafe_ptr=at(room), length=n), place) else 0
        var skip = place % PAGE
        var whole = (skip + n + PAGE - 1) // PAGE * PAGE
        var got = 0
        while got < skip + n:
            var more = external_call["pread64", Int](self.fd, at(room + got), whole - got, place - skip + got)
            if more <= 0:
                return 0
            got += more
        return room + skip


struct Writer(Movable):
    """Makes a new file, from its beginning to its end, that only its owner can read."""

    var fd: Int32
    var at: Int

    def __init__(out self, path: String) raises:
        var z = zero(path)
        self.fd = external_call["open64", Int32](z.unsafe_ptr(), Int32(0x241), Int32(0o600))  # O_WRONLY | O_CREAT | O_TRUNC
        self.at = 0
        if self.fd < 0:
            raise Error("cannot write ", path)

    def __deinit__(deinit self):
        _ = external_call["close", Int32](self.fd)

    def write[T: DType](mut self, source: Span[Scalar[T], _]) raises:
        var n = len(source) * size_of[Scalar[T]]()
        var from_ = source.unsafe_ptr().unsafe_bitcast[UInt8]()
        var sent = 0
        while sent < n:
            var more = external_call["pwrite64", Int](self.fd, from_.unsafe_offset(sent), n - sent, self.at)
            if more <= 0:
                raise Error("cannot write: is the disk full?")
            sent += more
            self.at += more


def make_dir(path: String):
    """A folder that only its owner can look into, with those above it."""
    for i in range(1, path.byte_length() + 1):
        if i == path.byte_length() or path.as_bytes()[i] == 47:
            var z = zero(String(StringSpan(unsafe_from_utf8=path.as_bytes()[:i])))
            _ = external_call["mkdirat", Int32](Int32(-100), z.unsafe_ptr(), UInt32(0o700))  # AT_FDCWD


def rename_file(source: String, to: String) raises:
    var a = zero(source)
    var b = zero(to)
    if external_call["rename", Int32](a.unsafe_ptr(), b.unsafe_ptr()):
        raise Error("cannot rename ", source)


def remove_file(path: String):
    var z = zero(path)
    _ = external_call["unlink", Int32](z.unsafe_ptr())


def read_text(path: String) raises -> String:
    with open(path, "r") as f:
        return f.read()


struct Mapped(Movable):
    """A whole file as memory. Nothing of it takes RAM that others could need: the system can drop it and read it again."""

    var address: Int
    var size: Int

    def __init__(out self, path: String) raises:
        var f = File(path)
        self.size = f.size()
        self.address = external_call["mmap", Int](0, max(self.size, 1), Int32(1), Int32(2), f.fd, 0)
        if self.address == -1:
            raise Error("cannot map ", path)

    def __deinit__(deinit self):
        _ = external_call["munmap", Int32](self.address, max(self.size, 1))

    def numbers(self, place: Int, n: Int) -> Span[UInt32, MutUntrackedOrigin]:
        return Span[UInt32, MutUntrackedOrigin](unsafe_ptr=Pointer[UInt32, MutUntrackedOrigin](unsafe_from_address=self.address + place), length=n)


struct Room(Movable):
    """Memory that begins at a page. Whoever has its address, or a part of it, must keep it."""

    var address: Int

    def __init__(out self, size: Int):
        self.address = external_call["aligned_alloc", Int](PAGE, (size + 3 * PAGE) // PAGE * PAGE)

    def __deinit__(deinit self):
        external_call["free", NoneType](self.address)

    def part(self, first: Int, n: Int) -> Span[UInt8, MutUntrackedOrigin]:
        return Span(unsafe_ptr=at(self.address + first), length=n)


# Settings


def set_variable(name: String, value: String):
    var n = zero(name)
    var v = zero(value)
    _ = external_call["setenv", Int32](n.unsafe_ptr(), v.unsafe_ptr(), Int32(1))
