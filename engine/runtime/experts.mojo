"""The experts: all of them in pinned RAM, `slots` of each layer in VRAM. The GPU's own code decides which (kernels/experts/)."""

from max.algorithm import sync_parallelize
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from base.system import File, Room
from kernels.experts.state import STATE_WIDTH, TOTAL_MISS, TOTAL_NEED
from memory.layers import Here, There
from runtime.max_c import I32, Lent, U8
from runtime.model import Model
from runtime.weights import block, pack

comptime READERS = 4  # threads that read experts from the file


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
    var here: List[Here]  # for each layer with experts, its two matrices: the slots
    var there: List[There]  # and all experts
    var state: DeviceBuffer[DType.int32]  # who is in which slot, and what has been copied

    def __init__(out self, gpu: DeviceContext[], about: Model, slots: Int) raises:
        """The places. `read` fills them."""
        self.gpu = gpu
        self.slots = slots
        self.layers = about.layers
        self.state = gpu.enqueue_create_buffer[DType.int32](about.layers * STATE_WIDTH)
        self.state.enqueue_fill(0)
        self.here = List[Here]()
        self.there = List[There]()
        for l in range(len(about.expert_files)):
            for part in range(2):
                self.here.append(gpu.enqueue_create_buffer[DType.uint8](slots * about.expert_bytes(l, part)))
            for part in range(2):
                self.there.append(gpu.enqueue_create_host_buffer[DType.uint8](about.experts * about.expert_bytes(l, part)))

    def read(self, about: Model) raises:
        read_experts(about, self.there)

    def lent_state(self) -> Lent:
        return Lent(Int(self.state.unsafe_ptr()), [self.layers, STATE_WIDTH], I32)

    def lent(self, about: Model) -> List[Lent]:
        """For each layer the slots of both matrices, then all experts' ones."""
        var out = List[Lent]()
        for i in range(0, len(self.here), 2):
            for part in range(2):
                ref shape = about.expert_shapes[i // 2][part]
                out.append(Lent(Int(self.here[i + part].unsafe_ptr()), [self.slots, shape[0], shape[1]], U8))
            for part in range(2):
                ref shape = about.expert_shapes[i // 2][part]
                out.append(Lent(Int(self.there[i + part].unsafe_ptr()), [about.experts, shape[0], shape[1]], U8, on_host=True))
        return out^

    def counters(self) raises -> Counters:
        var state = self.gpu.enqueue_create_host_buffer[DType.int32](self.layers * STATE_WIDTH)
        state.enqueue_copy_from(self.state)
        self.gpu.synchronize()
        var out = Counters()
        for l in range(self.layers):
            out.needed += Int(state[l * STATE_WIDTH + TOTAL_NEED])
            out.copied += Int(state[l * STATE_WIDTH + TOTAL_MISS])
        return out^


def read_experts(about: Model, experts: List[There]) raises:
    """All experts from the model's file(s), packed into the form that the GPU operations read."""
    var files = List[File]()
    for p in about.paths:
        files.append(File(p, direct=True))
    var bad = List[Int](length=READERS, fill=0)
    var bad_at = Int(bad.unsafe_ptr())
    var jobs = len(about.expert_files) * 2 * about.experts

    def read_some(worker: Int) {imm}:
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
                ref parts = about.expert_files[l][part]
                var all = 0
                for t in parts:
                    all += t.rows // about.experts * t.row_blocks()
                var first = 0
                for t in parts:
                    var blocks = t.rows // about.experts * t.row_blocks()
                    var n = blocks * block(t.kind)[1]
                    var raw = files[t.file].read_near(room.address, n, t.place + e * n)
                    if not raw or not pack(t.kind, raw, blocks, Int(experts[2 * l + part].unsafe_ptr()) + e * about.expert_bytes(l, part), first, all):
                        Pointer[Int, MutUntrackedOrigin](unsafe_from_address=bad_at)[unsafe_offset=worker] = 1
                        return
                    first += blocks
            _ = room^
        except:
            Pointer[Int, MutUntrackedOrigin](unsafe_from_address=bad_at)[unsafe_offset=worker] = 1

    sync_parallelize(read_some, READERS)
    for b in bad:
        if b:
            raise Error("cannot read the experts from ", about.paths[0])
    _ = files^
