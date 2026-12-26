"""Runs a prepared model: one conversation at a time. All experts stay in pinned RAM; `slots` of each layer live in VRAM."""

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from std.memory import ArcPointer

from core.conversations import Conversations, Here, There
from kernels.experts.state import STATE_WIDTH, TOTAL_MISS, TOTAL_NEED
from core.loader import PAIRS_READERS, look_up_pairs, read_experts
from core.max_c import *
from core.model import Memory, Model, NUMBER, Tensor
from core.system import *
from core.weights import unpack

comptime DRAFT_MAX = 8  # most tokens verified in one speculative step


struct EngineConfig(Copyable, Movable):
    """Runtime settings for `Engine`."""

    var length: Int  # tokens a conversation can have
    var vram: Int  # max bytes of VRAM to use; 0 = auto
    var keep: Int  # bytes of RAM for other conversations; -1 = auto, 0 = disabled
    var slots: Int  # expert slots per layer in VRAM; 0 = auto
    var disk_cache: Bool  # persist long KV prefixes to SSD
    var speculative: Bool  # enable N-gram speculative decoding when supported

    def __init__(
        out self,
        length: Int = 32768,
        vram: Int = 0,
        keep: Int = -1,
        slots: Int = 0,
        disk_cache: Bool = True,
        speculative: Bool = True,
    ):
        self.length = length
        self.vram = vram
        self.keep = keep
        self.slots = slots
        self.disk_cache = disk_cache
        self.speculative = speculative


struct Lent(Copyable, Movable):
    """An input that stays the same from step to step."""

    var address: Int
    var shape: List[Int]
    var dtype: Int32
    var on_host: Bool

    def __init__(out self, address: Int, var shape: List[Int], dtype: Int32, on_host: Bool = False):
        self.address = address
        self.shape = shape^
        self.dtype = dtype
        self.on_host = on_host


struct Counters(Copyable, Movable):
    """What the expert cache has done so far, added up over the layers."""

    var needed: Int  # experts asked for
    var copied: Int  # of these, copied from RAM

    def __init__(out self):
        self.needed = 0
        self.copied = 0


def capture_slot(n: Int) -> Int:
    """Slot index for CUDA Graph capture/replay (1, 2, 4, 8 tokens), or -1."""
    if n == 1:
        return 0
    if n == 2:
        return 1
    if n == 4:
        return 2
    if n == 8:
        return 3
    return -1


struct Recorded(Movable):
    """A step for `n` tokens, recorded once as a CUDA Graph. Its inputs and outputs stay at fixed VRAM addresses."""

    var n: Int
    var row: DeviceBuffer[DType.float32]
    var ends: DeviceBuffer[DType.uint32]
    var start: DeviceBuffer[DType.int64]
    var return_n: List[Int64]
    var inputs: Inputs
    var given: List[Int]
    var logits: Int
    var token: Int

    def __init__(out self, e: Engine, n: Int) raises:
        self.n = n
        self.row = e.gpu.enqueue_create_buffer[DType.float32](n * e.about.row_width())
        self.ends = e.gpu.enqueue_create_buffer[DType.uint32](2)
        self.start = e.gpu.enqueue_create_buffer[DType.int64](1)
        self.return_n = [Int64(n)]
        var ends: List[UInt32] = [0, UInt32(n)]
        self.ends.enqueue_copy_from(Span(ends))
        e.gpu.synchronize()
        _ = ends^
        self.inputs = Inputs(e.max)
        self.inputs.lend(e.max, Int(self.row.unsafe_ptr()), [n, e.about.row_width()], F32)
        self.inputs.lend(e.max, Int(self.ends.unsafe_ptr()), [2], U32)
        self.inputs.lend(e.max, Int(self.start.unsafe_ptr()), [1], I64)
        if e.about.speculative:
            self.inputs.lend(e.max, Int(self.return_n.unsafe_ptr()), [1], I64, on_host=True)
        for x in e.staying:
            self.inputs.lend(e.max, x.address, x.shape.copy(), x.dtype, x.on_host)
        self.given = self.inputs.tensors(e.max)
        var key: List[UInt64] = [UInt64(n)]
        var count: List[Int] = [0]
        ref m = e.max
        var outs = m.lib.call["M_captureModelSync", Int](
            m.ctx, e.graph, Int(key.unsafe_ptr()), 1, Int(self.given.unsafe_ptr()), len(self.given), Int(count.unsafe_ptr()), m.status
        )
        m.check("recording a step")
        _ = key^
        _ = count^
        self.logits = data(m, peek[DType.int64](outs, 0).__int__())
        self.token = data(m, peek[DType.int64](outs, 1).__int__())


struct Engine(Movable):
    var about: Model
    var slots: Int
    var length: Int  # tokens a conversation can have
    var max: Max
    var gpu: DeviceContext[]
    var graph: Int
    var weights: Mapped
    var words: Room
    var pairs_file: Optional[File]
    var pairs_room: Room
    var pools: List[Here]
    var experts: List[There]
    var state: DeviceBuffer[DType.int32]
    var one: DeviceBuffer[DType.float32]
    var staying: List[Lent]
    var past: Conversations
    var recorded: List[Optional[ArcPointer[Recorded]]]
    var rows: HostBuffer[DType.float32]  # on their way to VRAM
    var start: HostBuffer[DType.int64]
    var return_n: List[Int64]
    var logits: HostBuffer[DType.float32]  # of the last token read, once `finish` has been called
    var token: HostBuffer[DType.int64]  # the likeliest next token(s), up to DRAFT_MAX
    var out_n: Int
    var speculative: Bool  # whether N-gram speculative decoding is active

    def __init__(out self, var about: Model, cfg: EngineConfig) raises:
        self = Engine(about^, cfg.length, cfg.vram, cfg.keep, cfg.slots, cfg.disk_cache, cfg.speculative)

    def __init__(
        out self,
        var about: Model,
        length: Int,
        vram: Int = 0,
        keep: Int = -1,
        slots: Int = 0,
        disk_cache: Bool = True,
        speculative: Bool = True,
    ) raises:
        """`vram`: the most bytes to use, 0 for what is free. `keep`: bytes of RAM for other conversations, -1 for what the PC can spare.
        `slots`: experts of each layer in VRAM, 0 for as many as fit."""
        about.set_length(length)
        self.length = length
        var fixed = about.memory_bytes() + about.chunk * about.working + about.weight_bytes
        if speculative and about.speculative:
            for m in about.memories:
                if m.fixed():
                    fixed += m.size()
        self.slots = slots
        if not slots:
            var each = len(about.expert_files) * (about.expert_bytes(0) + about.expert_bytes(1))
            self.slots = fit(fixed, each, about.experts, vram)
        var t = seconds()
        self.max = Max()
        self.gpu = DeviceContext()
        # MAX sizes its pinned pool from the first request: after a large one it grows far past what is asked for
        self.start = self.gpu.enqueue_create_host_buffer[DType.int64](MIB // 8)
        self.return_n = [Int64(1)]
        self.token = self.gpu.enqueue_create_host_buffer[DType.int64](DRAFT_MAX)
        self.out_n = 1
        self.rows = self.gpu.enqueue_create_host_buffer[DType.float32](about.chunk * about.row_width())
        self.logits = self.gpu.enqueue_create_host_buffer[DType.float32](about.vocab)
        self.weights = Mapped(about.folder + "/weights.bin")
        var addresses = List[Int]()
        for place in about.weight_places:
            addresses.append(self.weights.address + place)
        self.graph = self.max.open(about.folder + "/graph.mef", about.weight_names, addresses)
        _ = addresses^
        print(t"graph and weights ready in {tenths(seconds() - t)} s")

        # What stays in VRAM: the conversation's memory, the cache's state and the slots
        var memory = List[Here]()
        self.staying = List[Lent]()
        for m in about.memories:
            memory.append(self.gpu.enqueue_create_buffer[DType.uint8](m.size()))
            memory[len(memory) - 1].enqueue_fill(0)
            var dtype = F32 if m.fixed() else (FP8 if m.bytes == 1 else BF16)
            self.staying.append(Lent(Int(memory[len(memory) - 1].unsafe_ptr()), m.shape.copy(), dtype))
        self.state = self.gpu.enqueue_create_buffer[DType.int32](about.layers * STATE_WIDTH)
        self.state.enqueue_fill(0)
        self.staying.append(Lent(Int(self.state.unsafe_ptr()), [about.layers, STATE_WIDTH], I32))
        self.one = self.gpu.enqueue_create_buffer[DType.float32](1)
        self.one.enqueue_fill(1)
        self.staying.append(Lent(Int(self.one.unsafe_ptr()), [1, 1], F32))
        self.pools = List[Here]()
        self.experts = List[There]()
        for _ in range(len(about.expert_files)):
            for part in range(2):
                var n = about.expert_bytes(part)
                self.pools.append(self.gpu.enqueue_create_buffer[DType.uint8](self.slots * n))
                self.staying.append(Lent(Int(self.pools[len(self.pools) - 1].unsafe_ptr()), [self.slots, about.expert_shapes[part][0], about.expert_shapes[part][1]], U8))
            for part in range(2):
                var n = about.expert_bytes(part)
                self.experts.append(self.gpu.enqueue_create_host_buffer[DType.uint8](about.experts * n))
                self.staying.append(Lent(Int(self.experts[len(self.experts) - 1].unsafe_ptr()), [about.experts, about.expert_shapes[part][0], about.expert_shapes[part][1]], U8, on_host=True))
        self.gpu.synchronize()
        t = seconds()
        read_experts(about, self.experts)
        self.words = Room(about.words.rows * about.words.row_bytes())
        if not File(about.paths[about.words.file]).read(self.words.address, about.words.rows * about.words.row_bytes(), about.words.place):
            raise Error("cannot read the word table")
        if about.pairs:
            ref p = about.pairs.value()
            self.pairs_file = File(about.paths[p.table.file])
            self.pairs_room = Room(PAIRS_READERS * p.table.row_bytes())
        else:
            self.pairs_file = None
            self.pairs_room = Room(0)
        print(t"experts loaded in {tenths(seconds() - t)} s")
        var room = keep if keep >= 0 else spare_ram()
        var disk_dir = about.folder + "/kv" if disk_cache and keep != 0 else ""
        self.past = Conversations(self.gpu, memory^, about.memories.copy(), about.near, about.window, room, disk_dir^)
        self.recorded = [None, None, None, None]
        self.speculative = speculative and about.speculative
        self.about = about^

    # One step

    def look_up(self, ids: Span[Int, _], start: Int) raises:
        """The words' rows of the table (and any n-gram table rows from disk), on their way to VRAM."""
        ref w = self.about.words
        var width = self.about.row_width()
        var base = Int(self.rows.unsafe_ptr())
        for i in range(len(ids)):
            unpack(w.kind, self.words.address + ids[i] * w.row_bytes(), w.row_blocks(), base + i * width * NUMBER, self.about.words_scale)
        if not self.about.pairs:
            return
        look_up_pairs(self.about.pairs.value(), self.pairs_file.value(), self.pairs_room.address, ids, self.past.held, start, base, width, self.about.dim)

    def step(mut self, ids: Span[Int, _], start: Int, logits: Bool = True) raises:
        """Reads these tokens, the first of which is at position `start`. Then `token` and `logits` say what comes next.

        MAX hands the GPU over a thousand pieces of work a token. For single tokens that is recorded once and then replayed in one go.
        A replay repeats whatever the CPU decided, so all that changes (the token, the position, the cache's state) must be in VRAM.
        """
        if len(ids) == 0 or len(ids) > self.about.chunk or start + len(ids) > self.length:
            raise Error("so many tokens cannot be read at position ", start)
        for id in ids:
            if not 0 <= id < self.about.vocab:
                raise Error("there is no token ", id)
        var follows = start <= len(self.past.held)  # else there is a gap, and what comes after it cannot be reused
        self.past.overwrite(start, start + len(ids))
        self.look_up(ids, start)
        self.start[0] = Int64(start)
        var slot = capture_slot(len(ids))
        if slot >= 0:
            self.replay(slot, len(ids), logits)
        else:
            self.many(len(ids), logits)
        if follows:
            self.past.held.extend(ids)

    def many(mut self, n: Int, logits: Bool) raises:
        ref m = self.max
        self.gpu.synchronize()
        var ends: List[UInt32] = [0, UInt32(n)]
        var inputs = Inputs(m)
        inputs.lend(m, Int(self.rows.unsafe_ptr()), [n, self.about.row_width()], F32)
        inputs.lend(m, Int(ends.unsafe_ptr()), [2], U32)
        inputs.lend(m, Int(self.start.unsafe_ptr()), [1], I64)
        if self.about.speculative:
            self.return_n[0] = Int64(1)
            inputs.lend(m, Int(self.return_n.unsafe_ptr()), [1], I64, on_host=True)
        for x in self.staying:
            inputs.lend(m, x.address, x.shape.copy(), x.dtype, x.on_host)
        var out = m.lib.call["M_executeModelSync", Int](m.ctx, self.graph, inputs.map, m.status)
        _ = ends^
        m.check("reading")
        var a = tensor(m, out, "output0")
        var b = tensor(m, out, "output1")
        self.fetch(data(m, a), data(m, b), logits, 1)
        for t in [a, b]:
            m.lib.call["M_freeTensor"](t)
        m.lib.call["M_freeAsyncTensorMap"](out)
        inputs.free(m)

    def replay(mut self, slot: Int, n: Int, logits: Bool) raises:
        if not self.recorded[slot]:
            self.recorded[slot] = ArcPointer(Recorded(self, n))
        var r = self.recorded[slot].value()
        r[].row.enqueue_copy_from(self.rows.create_sub_buffer[DType.float32](0, n * self.about.row_width()))
        r[].start.enqueue_copy_from(self.start.create_sub_buffer[DType.int64](0, 1))
        self.gpu.synchronize()
        ref m = self.max
        var key: List[UInt64] = [UInt64(n)]
        m.lib.call["M_replayModelSync"](m.ctx, self.graph, Int(key.unsafe_ptr()), 1, Int(r[].given.unsafe_ptr()), len(r[].given), m.status)
        _ = key^
        m.check("writing")
        self.fetch(r[].logits, r[].token, logits, n if self.about.speculative else 1)

    def fetch(mut self, logits: Int, token: Int, both: Bool, out_n: Int = 1) raises:
        """Waits for the GPU, and brings back what a step has made."""
        self.max.wait()
        self.out_n = out_n
        var last_logits = logits + (out_n - 1) * self.about.vocab * NUMBER
        var a = DeviceBuffer[DType.float32](self.gpu, Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=last_logits), self.about.vocab, owning=False)
        var b = DeviceBuffer[DType.int64](self.gpu, Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=token), out_n, owning=False)
        if both:
            self.logits.enqueue_copy_from(a)
        self.token.create_sub_buffer[DType.int64](0, out_n).enqueue_copy_from(b)
        self.gpu.synchronize()

    def likeliest(self) -> Int:
        return Int(self.token[self.out_n - 1])

    def predicted(self, i: Int) -> Int:
        return Int(self.token[i])

    # Many

    def forget(mut self) raises:
        """Begins anew, as if nothing had been read."""
        self.past.forget()

    def warm_up(mut self) raises:
        """Reads something of every size once: the largest first, so that MAX has its room before it records a single token."""
        var nothing = List[Int](length=min(self.about.chunk, self.length), fill=0)
        self.step(nothing, 0)
        self.step(Span(nothing)[:1], 0)
        self.forget()

    def counters(self) raises -> Counters:
        var here = self.gpu.enqueue_create_host_buffer[DType.int32](self.about.layers * STATE_WIDTH)
        here.enqueue_copy_from(self.state)
        self.gpu.synchronize()
        var out = Counters()
        for l in range(self.about.layers):
            out.needed += Int(here[l * STATE_WIDTH + TOTAL_NEED])
            out.copied += Int(here[l * STATE_WIDTH + TOTAL_MISS])
        return out^


struct Reading(Movable):
    """Reads what is new in a conversation, piece by piece, so that others can do something between."""

    var ids: List[Int]
    var reused: Int  # tokens at the beginning that were still in memory
    var at: Int  # the next one to read
    var pieces: Int

    def __init__(out self, mut e: Engine, var ids: List[Int]) raises:
        if len(ids) == 0 or len(ids) > e.length:
            raise Error("a conversation of ", len(ids), " tokens cannot be read")
        self.reused = e.past.recall(ids)
        self.at = self.reused
        self.pieces = 0
        self.ids = ids^

    def next(mut self, mut e: Engine) raises -> Bool:
        """Reads up to a chunk; whether that was the last one."""
        var n = len(self.ids)
        var stop = max(n - e.past.tail, self.reused)  # the last few apart, if the next question may go back to where they begin
        var end = min(self.at + e.about.chunk, n)
        if self.at < stop:
            end = min(end, stop)
        if self.at < e.past.shared:
            end = min(end, e.past.shared)
        if self.at > self.reused and (self.pieces % e.past.sparse == 0 or self.at == stop):
            e.past.wish(self.at)
        e.step(Span(self.ids)[self.at : end], self.at)
        self.at = end
        self.pieces += 1
        if end == n:
            e.past.wish(stop)
            if n - self.reused >= 512:
                e.past.save_disk()
        if end == e.past.shared:
            e.past.wish(end)
        return end == n


def tenths(x: Float64) -> Float64:
    return Float64(Int(x * 10 + 0.5)) / 10
