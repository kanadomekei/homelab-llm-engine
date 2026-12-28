"""Runs a compiled graph on the GPU, step by step. MAX hands the GPU over a thousand pieces of work a token: for a few tokens that is recorded
once and then replayed in one go. A replay repeats whatever the CPU decided, so all that changes (the token, the position, the cache's
state) must be in VRAM."""

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from std.memory import ArcPointer

from base.system import *
from runtime.max_c import *
from runtime.prepared import Prepared

comptime RECORDED = [1, 2, 4, 8]  # so many tokens are read by replaying a recorded step
comptime LARGEST = 8  # of them
comptime TRIED = 4  # tokens that `Engine.try_out` reads: one that is certain, and a draft (front/drafts.mojo)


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

    def __init__(out self, r: Runner, n: Int) raises:
        self.n = n
        self.row = r.gpu.enqueue_create_buffer[DType.float32](n * r.width)
        self.ends = r.gpu.enqueue_create_buffer[DType.uint32](2)
        self.start = r.gpu.enqueue_create_buffer[DType.int64](1)
        self.return_n = [Int64(n)]
        var ends: List[UInt32] = [0, UInt32(n)]
        self.ends.enqueue_copy_from(Span(ends))
        r.gpu.synchronize()
        _ = ends^
        self.inputs = Inputs(r.max)
        r.lend(self.inputs, n, Int(self.row.unsafe_ptr()), Int(self.ends.unsafe_ptr()), Int(self.start.unsafe_ptr()), Int(self.return_n.unsafe_ptr()))
        self.given = self.inputs.tensors(r.max)
        var key: List[UInt64] = [UInt64(n)]
        var count: List[Int] = [0]
        ref m = r.max
        var outs = m.lib.call["M_captureModelSync", Int](
            m.ctx, r.graph, Int(key.unsafe_ptr()), 1, Int(self.given.unsafe_ptr()), len(self.given), Int(count.unsafe_ptr()), m.status
        )
        m.check("recording a step")
        _ = key^
        _ = count^
        self.logits = data(m, peek[DType.int64](outs, 0).__int__())
        self.token = data(m, peek[DType.int64](outs, 1).__int__())


struct Runner(Movable):
    """The graph with its weights, what goes into it and what comes out."""

    var width: Int  # numbers of a token's row
    var vocab: Int
    var max: Max
    var gpu: DeviceContext[]
    var graph: Int
    var weights: Mapped
    var names: List[String]  # of the graph's inputs, in its order
    var staying: Dict[String, Lent]  # those that are the same in every step; whoever has them adds them
    var recorded: List[Optional[ArcPointer[Recorded]]]
    var rows: HostBuffer[DType.float32]  # on their way to VRAM
    var start: HostBuffer[DType.int64]
    var return_n: List[Int64]
    var logits: HostBuffer[DType.float32]  # of the last token read, or of all that were tried out
    var token: HostBuffer[DType.int64]  # the likeliest next token(s), as many as were read by replaying
    var made: Int  # tokens of `token`
    var rows_here: Int  # of `logits`

    def __init__(out self, about: Prepared) raises:
        """After budget.fit, which tells MAX how much of the VRAM is its own."""
        self.width = about.row_width()
        self.vocab = about.vocab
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
        self.names = about.inputs.copy()
        self.staying = Dict[String, Lent]()
        self.recorded = List[Optional[ArcPointer[Recorded]]](length=len(materialize[RECORDED]()), fill=None)

    def row_address(self) -> Int:
        """Where the rows of the next step's tokens belong."""
        return Int(self.rows.unsafe_ptr())

    def lend(self, mut to: Inputs, n: Int, rows: Int, ends: Int, start: Int, wanted: Int) raises:
        """All that the graph asks for, by the names that `Definition.inputs` in models/ gives them: the addresses of what belongs to this
        step of `n` tokens, and what stays."""
        for name in self.names:
            if name == "rows":
                to.lend(self.max, rows, [n, self.width], F32)
            elif name == "ends":
                to.lend(self.max, ends, [2], U32)
            elif name == "start":
                to.lend(self.max, start, [1], I64)
            elif name == "wanted":
                to.lend(self.max, wanted, [1], I64, on_host=True)
            elif name in self.staying:
                ref x = self.staying[name]
                to.lend(self.max, x.address, x.shape.copy(), x.dtype, x.on_host)
            else:
                raise Error("the graph asks for ", name, ", which this engine does not know: prepare the model again")

    def step(mut self, n: Int, start: Int, logits: Bool, each: Bool) raises:
        """Reads the `n` tokens whose rows are there, the first of which is at position `start`. Brings back the logits if they are wanted,
        with `each` those after every token."""
        self.start[0] = Int64(start)
        for i in range(len(materialize[RECORDED]())):
            if materialize[RECORDED]()[i] == n:
                self.replay(i, n, logits, each)
                return
        self.read(n, logits)

    def read(mut self, n: Int, logits: Bool) raises:
        ref m = self.max
        self.gpu.synchronize()
        var ends: List[UInt32] = [0, UInt32(n)]
        var inputs = Inputs(m)
        self.return_n[0] = Int64(1)
        self.lend(inputs, n, Int(self.rows.unsafe_ptr()), Int(ends.unsafe_ptr()), Int(self.start.unsafe_ptr()), Int(self.return_n.unsafe_ptr()))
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
        r[].row.enqueue_copy_from(self.rows.create_sub_buffer[DType.float32](0, n * self.width))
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
        var n = self.rows_here * self.vocab
        var a = DeviceBuffer[DType.float32](self.gpu, Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=logits + first * self.vocab * NUMBER), n, owning=False)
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
        var row = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(self.logits.unsafe_ptr()) + i * self.vocab * NUMBER)
        return Span[Float32, MutUntrackedOrigin](unsafe_ptr=row, length=self.vocab)

    def last_logits(self) -> Span[Float32, MutUntrackedOrigin]:
        return self.logits_after(self.rows_here - 1)
