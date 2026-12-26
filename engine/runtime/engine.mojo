"""Runs a prepared model: one conversation at a time. All experts stay in pinned RAM; `slots` of each layer live in VRAM."""

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from std.memory import ArcPointer

from base.system import *
from memory.conversations import Conversations
from memory.disk import Disk
from memory.layers import Here, Layers
from runtime.budget import fit, spare_ram
from runtime.experts import Counters, Experts
from runtime.max_c import *
from runtime.model import Model
from runtime.words import Words

comptime RECORDED = [1, 2, 4, 8]  # so many tokens are read by replaying a recorded step
comptime LARGEST = 8  # of them
comptime TRIED = 4  # tokens that `try_out` reads: one that is certain, and a draft (front/drafts.mojo)


struct Settings(Copyable, Movable):
    """What can be chosen when an engine starts."""

    var length: Int  # tokens a conversation can have
    var vram: Int  # the most bytes to use; 0 for what is free
    var keep: Int  # bytes of RAM for other conversations; -1 for what the PC can spare, 0 for none, on the SSD neither
    var slots: Int  # experts of each layer in VRAM; 0 for as many as fit
    var saved: String  # the folder where conversations stay when the engine ends; "" for nowhere
    var drafts: Bool  # whether several tokens are tried at once (front/drafts.mojo)

    def __init__(out self, length: Int = 32768, *, vram: Int = 0, keep: Int = -1, slots: Int = 0, var saved: String = "", drafts: Bool = True):
        self.length = length
        self.vram = vram
        self.keep = keep
        self.slots = slots
        self.saved = saved^
        self.drafts = drafts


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
    var length: Int  # tokens a conversation can have
    var max: Max
    var gpu: DeviceContext[]
    var graph: Int
    var weights: Mapped
    var words: Words
    var experts: Experts
    var one: DeviceBuffer[DType.float32]
    var staying: List[Lent]
    var past: Conversations
    var recorded: List[Optional[ArcPointer[Recorded]]]
    var rows: HostBuffer[DType.float32]  # on their way to VRAM
    var start: HostBuffer[DType.int64]
    var return_n: List[Int64]
    var logits: HostBuffer[DType.float32]  # of the last token read, or of all that were tried out
    var token: HostBuffer[DType.int64]  # the likeliest next token(s), as many as were read by replaying
    var made: Int  # tokens of `token`
    var rows_here: Int  # of `logits`
    var drafts: Bool  # whether several tokens are tried at once

    def __init__(out self, var about: Model, how: Settings) raises:
        about.set_length(how.length)
        self.length = how.length
        self.drafts = how.drafts
        var fixed = about.memory_bytes() + about.chunk * about.working + about.weight_bytes
        for m in about.memories:
            if self.drafts and m.fixed():  # Layers.mark copies these
                fixed += m.size()
        var slots = how.slots
        if not slots:
            var each = len(about.expert_files) * (about.expert_bytes(0) + about.expert_bytes(1))
            slots = fit(fixed, each, about.experts, how.vram)
        var t = seconds()
        self.max = Max()
        self.gpu = DeviceContext()
        # MAX sizes its pinned pool from the first request: after a large one it grows far past what is asked for
        self.start = self.gpu.enqueue_create_host_buffer[DType.int64](MIB // 8)
        self.return_n = [Int64(1)]
        self.token = self.gpu.enqueue_create_host_buffer[DType.int64](LARGEST)
        self.made = 1
        self.rows_here = 1
        self.rows = self.gpu.enqueue_create_host_buffer[DType.float32](about.chunk * about.row_width())
        self.logits = self.gpu.enqueue_create_host_buffer[DType.float32](TRIED * about.vocab)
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
        self.experts = Experts(self.gpu, about, slots)
        self.staying.append(self.experts.lent_state())
        self.one = self.gpu.enqueue_create_buffer[DType.float32](1)
        self.one.enqueue_fill(1)
        self.staying.append(Lent(Int(self.one.unsafe_ptr()), [1, 1], F32))
        self.staying.extend(self.experts.lent(about))
        self.gpu.synchronize()
        t = seconds()
        self.experts.read(about)
        self.words = Words(about)
        print(t"experts loaded in {tenths(seconds() - t)} s")
        var layers = Layers(self.gpu, memory^, about.memories.copy(), about.near, about.window)
        self.past = Conversations(layers^, how.keep if how.keep >= 0 else spare_ram(), Disk(how.saved if how.keep else "", about.identity))
        self.recorded = List[Optional[ArcPointer[Recorded]]](length=len(materialize[RECORDED]()), fill=None)
        self.about = about^

    # One step

    def step(mut self, ids: Span[Int, _], start: Int, logits: Bool = True, each: Bool = False) raises:
        """Reads these tokens, the first of which is at position `start`. Then `token` and `logits` say what comes next,
        with `each` after every one of them.

        MAX hands the GPU over a thousand pieces of work a token. For single tokens that is recorded once and then replayed in one go.
        A replay repeats whatever the CPU decided, so all that changes (the token, the position, the cache's state) must be in VRAM.
        """
        if len(ids) == 0 or len(ids) > self.about.chunk or start + len(ids) > self.length:
            raise Error("so many tokens cannot be read at position ", start)
        for id in ids:
            if not 0 <= id < self.about.vocab:
                raise Error("there is no token ", id)
        var follows = start <= len(self.past.now.held)  # else there is a gap, and what comes after it cannot be reused
        self.past.overwrite(start, start + len(ids))
        self.words.look_up(ids, self.past.now.held, start, Int(self.rows.unsafe_ptr()))
        self.start[0] = Int64(start)
        var recorded = -1
        for i in range(len(materialize[RECORDED]())):
            if materialize[RECORDED]()[i] == len(ids):
                recorded = i
        if recorded >= 0:
            self.replay(recorded, len(ids), logits, each)
        else:
            self.many(len(ids), logits)
        if follows:
            self.past.now.held.extend(ids)

    def many(mut self, n: Int, logits: Bool) raises:
        ref m = self.max
        self.gpu.synchronize()
        var ends: List[UInt32] = [0, UInt32(n)]
        var inputs = Inputs(m)
        inputs.lend(m, Int(self.rows.unsafe_ptr()), [n, self.about.row_width()], F32)
        inputs.lend(m, Int(ends.unsafe_ptr()), [2], U32)
        inputs.lend(m, Int(self.start.unsafe_ptr()), [1], I64)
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

    def replay(mut self, slot: Int, n: Int, logits: Bool, each: Bool) raises:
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
        self.fetch(r[].logits, r[].token, logits, n, each)

    def fetch(mut self, logits: Int, token: Int, wanted: Bool, made: Int = 1, each: Bool = False) raises:
        """Waits for the GPU, and brings back what a step has made: `made` rows of logits and as many tokens. `each`: all of the rows."""
        self.max.wait()
        self.made = made
        self.rows_here = made if each else 1
        var first = made - self.rows_here
        var n = self.rows_here * self.about.vocab
        var a = DeviceBuffer[DType.float32](self.gpu, Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=logits + first * self.about.vocab * NUMBER), n, owning=False)
        var b = DeviceBuffer[DType.int64](self.gpu, Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=token), made, owning=False)
        if wanted:
            self.logits.create_sub_buffer[DType.float32](0, n).enqueue_copy_from(a)
        self.token.create_sub_buffer[DType.int64](0, made).enqueue_copy_from(b)
        self.gpu.synchronize()

    def predicted(self, i: Int) -> Int:
        """The likeliest token after the i-th that was tried."""
        return Int(self.token[i])

    def likeliest(self) -> Int:
        """The likeliest token after all that was read."""
        return self.predicted(self.made - 1)

    def logits_after(self, i: Int) -> Span[Float32, MutUntrackedOrigin]:
        """How likely every token is after the i-th that was tried."""
        var row = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(self.logits.unsafe_ptr()) + i * self.about.vocab * NUMBER)
        return Span[Float32, MutUntrackedOrigin](unsafe_ptr=row, length=self.about.vocab)

    def last_logits(self) -> Span[Float32, MutUntrackedOrigin]:
        return self.logits_after(self.rows_here - 1)

    # Trying tokens that may turn out wrong

    def try_out(mut self, ids: Span[Int, _], start: Int, logits: Bool) raises:
        """Reads `TRIED` tokens of which only the first is certain. `predicted` and `logits_after` say what comes after each."""
        self.past.mark()
        self.step(ids, start, logits, each=True)

    def take_back(mut self, ids: Span[Int, _], start: Int, right: Int, go_on: Bool) raises:
        """After `try_out`: of these tokens only the first `right` were right. `go_on`: more will be read after them."""
        var again = self.past.take_back(right)
        if not go_on:
            return
        var at = 0
        while at < again:  # in sizes that are recorded
            var n = 2 if again - at >= 2 else 1
            self.step(ids[at : at + n], start + at, False)
            at += n

    def draft_cost(self) -> Float64:
        """How many single tokens could be read in the time that `try_out` takes, with what `take_back` does then."""
        return 2.0 if self.past.layers.fixed else 1.5

    # Many

    def forget(mut self) raises:
        """Begins anew, as if nothing had been read."""
        self.past.forget()

    def warm_up(mut self) raises:
        """Reads something of every size once: the largest first, so that MAX has its room before it records a single token."""
        var nothing = List[Int](length=min(self.about.chunk, self.length), fill=0)
        self.step(nothing, 0)
        self.step(Span(nothing)[:1], 0)
        if self.drafts:
            self.step(Span(nothing)[:TRIED], 0)
        self.forget()

    def counters(self) raises -> Counters:
        return self.experts.counters()
