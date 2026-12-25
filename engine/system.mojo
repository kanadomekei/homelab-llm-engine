"""What the engine asks of Linux: files, memory, time and settings. Addresses are whole numbers here."""

from std.ffi import OwnedDLHandle, external_call
from std.time import perf_counter_ns

comptime Bytes = Pointer[UInt8, MutUntrackedOrigin]
comptime PAGE = 4096


def at(address: Int) -> Bytes:
    return Bytes(unsafe_from_address=address)


def peek[T: DType](address: Int, i: Int = 0) -> Scalar[T]:
    return Pointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=i]


def zero(text: String) -> List[UInt8]:
    """The text as C wants it. Keep it (`_ = z^`) until the call is over: Mojo frees values after their last use."""
    var out = List[UInt8](text.as_bytes())
    out.append(0)
    return out^


def seconds() -> Float64:
    return Float64(perf_counter_ns()) / 1e9


def move(to: Int, source: Int, n: Int):
    _ = external_call["memcpy", Int](to, source, n)


# Files


struct File(Movable):
    """A file to read from any place, also by several threads at once."""

    var fd: Int32
    var direct: Bool  # past the system's own copy in RAM, which a file of 20 GB would fill

    def __init__(out self, path: String, direct: Bool = False) raises:
        var z = zero(path)
        self.fd = external_call["open64", Int32](Int(z.unsafe_ptr()), Int32(0x4000 if direct else 0), Int32(0))
        self.direct = direct and self.fd >= 0
        if direct and self.fd < 0:  # not every file system can
            self.fd = external_call["open64", Int32](Int(z.unsafe_ptr()), Int32(0), Int32(0))
        _ = z^
        if self.fd < 0:
            raise Error("cannot open ", path)

    def __deinit__(deinit self):
        _ = external_call["close", Int32](self.fd)

    def size(self) -> Int:
        return external_call["lseek", Int](self.fd, 0, Int32(2))

    def read(self, into: Int, n: Int, place: Int) -> Bool:
        """Whether all `n` bytes from `place` on are now at `into`."""
        var got = 0
        while got < n:
            var more = external_call["pread64", Int](self.fd, into + got, n - got, place + got)
            if more <= 0:
                return False
            got += more
        return True

    def read_near(self, room: Int, n: Int, place: Int) -> Int:
        """Reads into `room`, which begins at a page and has two pages more than `n`. Returns where the bytes are, or 0."""
        if not self.direct:
            return room if self.read(room, n, place) else 0
        var skip = place % PAGE
        var whole = (skip + n + PAGE - 1) // PAGE * PAGE
        var got = 0
        while got < skip + n:
            var more = external_call["pread64", Int](self.fd, room + got, whole - got, place - skip + got)
            if more <= 0:
                return 0
            got += more
        return room + skip


struct Writer(Movable):
    """Creates or overwrites a file sequentially."""

    var fd: Int32
    var at: Int

    def __init__(out self, path: String) raises:
        var z = zero(path)
        self.fd = external_call["open64", Int32](Int(z.unsafe_ptr()), Int32(0x241), Int32(0o644))  # O_WRONLY | O_CREAT | O_TRUNC
        self.at = 0
        _ = z^
        if self.fd < 0:
            raise Error("cannot write ", path)

    def __deinit__(deinit self):
        _ = external_call["close", Int32](self.fd)

    def write(mut self, source: Int, n: Int) -> Bool:
        var sent = 0
        while sent < n:
            var more = external_call["pwrite64", Int](self.fd, source + sent, n - sent, self.at)
            if more <= 0:
                return False
            sent += more
            self.at += more
        return True


def make_dir(path: String):
    var z = zero(path)
    _ = external_call["mkdirat", Int32](Int32(-100), Int(z.unsafe_ptr()), UInt32(0o755))  # AT_FDCWD
    _ = z^


def rename_file(src: String, dst: String):
    var a = zero(src)
    var b = zero(dst)
    _ = external_call["rename", Int32](Int(a.unsafe_ptr()), Int(b.unsafe_ptr()))
    _ = a^
    _ = b^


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
    """Memory that begins at a page."""

    var address: Int

    def __init__(out self, size: Int):
        self.address = external_call["aligned_alloc", Int](PAGE, (size + 3 * PAGE) // PAGE * PAGE)

    def __deinit__(deinit self):
        external_call["free", NoneType](self.address)


# Settings


def set_variable(name: String, value: String):
    var n = zero(name)
    var v = zero(value)
    _ = external_call["setenv", Int32](Int(n.unsafe_ptr()), Int(v.unsafe_ptr()), Int32(1))
    _ = n^
    _ = v^


# How much of the GPU's memory the engine takes, and how much RAM for conversations. Left alone, MAX takes all that is free when it
# records a step, and nothing says how many experts would have fitted. So the engine adds up what it needs, gives the rest to the
# experts, and tells MAX where to stop.

comptime MIB = 1 << 20
comptime SPARE = 300 * MIB  # left free for the screen and other programs
comptime CONTEXT = 200 * MIB  # what CUDA takes for itself and the kernels' code
comptime SLACK = 48 * MIB  # lost between the pieces
comptime MANAGER = "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_"


def free_vram() raises -> Int:
    """Bytes of the first GPU's memory that nobody uses, from NVIDIA's management library. Asked before MAX starts."""
    var nvml = OwnedDLHandle("libnvidia-ml.so.1")
    if nvml.call["nvmlInit_v2", Int32]() != 0:
        raise Error("NVIDIA's driver does not answer")
    var device: List[Int] = [0]
    var sizes: List[Int] = [0, 0, 0]  # all, free, used
    _ = nvml.call["nvmlDeviceGetHandleByIndex_v2", Int32](UInt32(0), Int(device.unsafe_ptr()))
    var bad = nvml.call["nvmlDeviceGetMemoryInfo", Int32](device[0], Int(sizes.unsafe_ptr()))
    _ = nvml.call["nvmlShutdown", Int32]()
    if bad:
        raise Error("the GPU does not say how much memory is free")
    return sizes[1]


def fit(fixed: Int, each: Int, most: Int, vram: Int) raises -> Int:
    """How many experts of each layer fit: `fixed` bytes are needed without any, `each` for one in every layer.

    `vram`: the most bytes to use; 0 for all that is free but a little.
    """
    var room = vram if vram else free_vram() - SPARE
    var slots = min(most, (room - CONTEXT - SLACK - fixed) // each)
    if slots < 1:
        raise Error(room // MIB, " MiB of free VRAM are too few; ", (fixed + CONTEXT + SLACK + each) // MIB, " are needed")
    set_variable(MANAGER + "SIZE", String(fixed + slots * each + SLACK))
    set_variable(MANAGER + "VMM_PAGE_MB", "2")  # it takes memory in pieces of this size
    return slots


def spare_ram() raises -> Int:
    """How many bytes of RAM other conversations may take, once the experts are loaded: up to 2 GB, with 5 GB left for other programs.

    MAX takes such memory in pieces of 1.3 GB, so up to twice as much can go.
    """
    for line in read_text("/proc/meminfo").split("\n"):
        if line.startswith("MemAvailable:"):
            var available = atol(String(line).split(":")[1].replace("kB", "").strip()) << 10
            return max(min(2048 * MIB, (available - (5 << 30)) // 2), 0)
    return 0
