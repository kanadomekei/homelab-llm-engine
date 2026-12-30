"""The experts: `slots` of each layer in VRAM, and all of them in pinned RAM, from where the GPU's own code brings what is missing
(kernels/experts/). If all fit in VRAM, the cache is full from the beginning, nothing is ever missing, and none stay in RAM."""

from max.algorithm import sync_parallelize
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from base.system import File, Room
from shared.agreed import bytes_of_16, form_of
from shared.cache_state import OWNER, STATE_WIDTH, TOTAL_MISS, TOTAL_NEED
from memory.layers import Here, There
from runtime.max_c import I32, Lent, U8
from runtime.prepared import Prepared
from runtime.weights import pack

comptime READERS = 4  # threads that read experts from the file
comptime READ = 0  # what can go wrong there
comptime UNREADABLE = 1
comptime UNFIT = 2


struct Counters(Copyable, Movable):
    """What the expert cache has done so far, added up over the layers."""

    var needed: Int  # experts asked for
    var copied: Int  # of these, copied from RAM

    def __init__(out self, needed: Int = 0, copied: Int = 0):
        self.needed = needed
        self.copied = copied


struct Experts(Movable):
    var gpu: DeviceContext[]
    var slots: Int
    var layers: Int  # those without experts too
    var stay: Bool  # whether all have a slot
    var here: List[Here]  # for each layer with experts, its two matrices: the slots
    var there: List[There]  # and all experts. If they stay in VRAM, only room for one layer's, on their way there
    var state: DeviceBuffer[DType.int32]  # who is in which slot, and what has been copied

    def __init__(out self, gpu: DeviceContext[], about: Prepared, slots: Int, *, empty: Bool = False) raises:
        """The places. `read` fills them. `empty`: they stay so, all experts are nothing but zeros; to measure what a step needs."""
        self.gpu = gpu
        self.slots = slots
        self.layers = about.layers
        self.stay = slots == about.experts
        self.state = gpu.enqueue_create_buffer[DType.int32](about.layers * STATE_WIDTH)
        self.state.enqueue_fill(0)
        self.here = List[Here]()
        self.there = List[There]()
        var largest: List[Int] = [0, 0]
        for l in range(len(about.expert_files)):
            for part in range(2):
                var bytes = about.expert_bytes(l, part)
                self.here.append(gpu.enqueue_create_buffer[DType.uint8](slots * bytes))
                largest[part] = max(largest[part], about.experts * bytes)
            if not self.stay and not empty:
                for part in range(2):
                    self.there.append(gpu.enqueue_create_host_buffer[DType.uint8](about.experts * about.expert_bytes(l, part)))
        if not len(self.there) and len(self.here):
            for part in range(2):
                self.there.append(gpu.enqueue_create_host_buffer[DType.uint8](largest[part]))
                self.there[part].enqueue_fill(0)

    def read(self, about: Prepared) raises:
        """All experts from the model's file(s), packed into the form that the GPU operations read."""
        for l in range(len(about.expert_files)):
            check_form(about, l)
        if not self.stay:
            var places = List[Int]()
            for room in self.there:
                places.append(Int(room.unsafe_ptr()))
            read_experts(about, 0, places)
            return
        for l in range(len(about.expert_files)):
            read_experts(about, l, [Int(self.there[0].unsafe_ptr()), Int(self.there[1].unsafe_ptr())])
            for part in range(2):
                var bytes = about.experts * about.expert_bytes(l, part)
                self.here[2 * l + part].enqueue_copy_from(self.there[part].create_sub_buffer[DType.uint8](0, bytes))
            self.gpu.synchronize()
        var full = self.gpu.enqueue_create_host_buffer[DType.int32](self.layers * STATE_WIDTH)
        full.enqueue_fill(0)
        self.gpu.synchronize()
        for l in range(self.layers):
            for e in range(about.experts):
                full[l * STATE_WIDTH + OWNER + e] = Int32(e + 1)
        self.state.enqueue_copy_from(full)
        self.gpu.synchronize()

    def lent_state(self) -> Lent:
        return Lent(Int(self.state.unsafe_ptr()), [self.layers, STATE_WIDTH], I32)

    def lend(self, about: Prepared, mut to: Dict[String, Lent]) raises:
        """The graph's inputs for each layer: the slots of both matrices, and all experts' ones."""
        var names = ["a", "b"]
        for l in range(len(about.expert_shapes)):
            for part in range(2):
                ref shape = about.expert_shapes[l][part]
                var end = String(".", about.first_with_experts + l, ".", names[part])
                var room = 2 * l + part if len(self.there) == len(self.here) else part
                to["slots" + end] = Lent(Int(self.here[2 * l + part].unsafe_ptr()), [self.slots, shape[0], shape[1]], U8)
                to["experts" + end] = Lent(Int(self.there[room].unsafe_ptr()), [about.experts, shape[0], shape[1]], U8, on_host=True)

    def state_now(self) raises -> HostBuffer[DType.int32]:
        """A copy of the cache's state."""
        var state = self.gpu.enqueue_create_host_buffer[DType.int32](self.layers * STATE_WIDTH)
        state.enqueue_copy_from(self.state)
        self.gpu.synchronize()
        return state^

    def bring(self, l: Int, expert: Int, slot: Int) raises:
        """Copies an expert of the l-th layer that has some from RAM into a slot. The state must say so afterwards."""
        for part in range(2):
            var bytes = len(self.here[2 * l + part]) // self.slots
            var source = self.there[2 * l + part].create_sub_buffer[DType.uint8](expert * bytes, bytes)
            self.here[2 * l + part].create_sub_buffer[DType.uint8](slot * bytes, bytes).enqueue_copy_from(source)

    def counters(self) raises -> Counters:
        var state = self.state_now()
        var out = Counters()
        for l in range(self.layers):
            out.needed += Int(state[l * STATE_WIDTH + TOTAL_NEED])
            out.copied += Int(state[l * STATE_WIDTH + TOTAL_MISS])
        return out^


def check_form(about: Prepared, l: Int) raises:
    """Whether what `pack` makes of the file's experts is what the graph was compiled for, in form and size: else it would write past their
    places, or the answers would be wrong without an error."""
    for part in range(2):
        var bits = 0
        for t in about.expert_files[l][part]:
            var form = form_of(t.kind).read_as
            if form != about.expert_forms[l]:
                raise Error("the graph reads the experts of layer ", about.first_with_experts + l, " in ", about.expert_forms[l], ", but the file's become ", form, ": prepare the model again")
            bits += t.rows // about.experts * t.columns * bytes_of_16(form)
        if bits != 16 * about.expert_bytes(l, part):
            raise Error("the experts of layer ", about.first_with_experts + l, " have another size than the graph was compiled for: prepare the model again")


def read_experts(about: Prepared, first_layer: Int, places: List[Int]) raises:
    """Those of as many layers with experts as there are `places` for, two for each layer: the addresses of its matrices."""
    var files = List[File]()
    for p in about.paths:
        files.append(File(p, direct=True))
    var bad = List[Int](length=READERS, fill=READ)
    var bad_at = Int(bad.unsafe_ptr())
    var places_at = Int(places.unsafe_ptr())
    var jobs = len(places) * about.experts

    def read_some(worker: Int) {imm}:
        var told = Pointer[Int, MutUntrackedOrigin](unsafe_from_address=bad_at).unsafe_offset(worker)
        try:
            var largest = 0
            for both in about.expert_files:
                for parts in both:
                    for t in parts:
                        largest = max(largest, t.rows // about.experts * t.row_bytes())
            var room = Room(largest)
            for job in range(worker, jobs, READERS):
                var e = job % about.experts
                var part = job // about.experts % 2
                var l = job // about.experts // 2
                ref parts = about.expert_files[first_layer + l][part]
                var place = Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=places_at)[unsafe_offset=2 * l + part]
                var all = 0
                for t in parts:
                    all += t.rows // about.experts * t.row_blocks()
                var first = 0
                for t in parts:
                    var blocks = t.rows // about.experts * t.row_blocks()
                    var n = blocks * form_of(t.kind).bytes
                    var raw = files[t.file].read_near(room.address, n, t.place + e * n)
                    if not raw:
                        told[] = UNREADABLE
                        return
                    if not pack(t.kind, raw, blocks, place + e * about.expert_bytes(first_layer + l, part), first, all):
                        told[] = UNFIT
                        return
                    first += blocks
            _ = room^
        except:
            told[] = UNREADABLE

    sync_parallelize(read_some, READERS)
    for b in bad:
        if b == UNREADABLE:
            raise Error("cannot read the experts from ", about.paths[0])
        if b == UNFIT:
            raise Error("a scale of the experts does not fit in float16: this file cannot be used")
    _ = files^
