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
comptime OUTPUTS = 2  # of the graph: the logits, and the likeliest tokens
comptime TRIED = 4  # tokens that `Engine.try_out` reads: one that is certain, and a draft (front/drafts.mojo)


struct Recorded(Movable):
    """A step for `n` tokens, recorded once as a CUDA Graph, with the places in VRAM where it finds its inputs."""

    var row: DeviceBuffer[DType.float32]
    var ends: DeviceBuffer[DType.uint32]
    var start: DeviceBuffer[DType.int64]
    var wanted: List[Int64]
    var step: Recording

    def __init__(out self, r: Runner, n: Int) raises:
        self.row = r.gpu.enqueue_create_buffer[DType.float32](n * r.width)
        self.ends = r.gpu.enqueue_create_buffer[DType.uint32](2)
        self.start = r.gpu.enqueue_create_buffer[DType.int64](1)
        self.wanted = [Int64(n)]
        var ends: List[UInt32] = [0, UInt32(n)]
        self.ends.enqueue_copy_from(Span(ends))
        r.gpu.synchronize()
        _ = ends^
        var inputs = r.inputs(n, Int(self.row.unsafe_ptr()), Int(self.ends.unsafe_ptr()), Int(self.start.unsafe_ptr()), Int(self.wanted.unsafe_ptr()))
        self.step = Recording(r.model, n, inputs^)

    def __deinit__(deinit self):
        _ = self.step^  # before the places that it reads


struct Runner(Movable):
    """The graph with its weights, what goes into it and what comes out."""

    var width: Int  # numbers of a token's row
    var vocab: Int
    var gpu: DeviceContext[]
    var model: ArcPointer[Model]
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
        var max = ArcPointer(Max())
        self.gpu = DeviceContext()
        # MAX sizes its pinned pool from the first request: after a large one it grows far past what is asked for
        self.start = self.gpu.enqueue_create_host_buffer[DType.int64](MIB // 8)
        self.return_n = [Int64(1)]
        self.token = self.gpu.enqueue_create_host_buffer[DType.int64](LARGEST)
        self.made = 1
        self.rows_here = 1
        self.rows = self.gpu.enqueue_create_host_buffer[DType.float32](about.chunk * about.row_width())
        self.logits = self.gpu.enqueue_create_host_buffer[DType.float32](TRIED * about.vocab)
        self.model = ArcPointer(Model(max, about.folder + "/graph.mef", Mapped(about.folder + "/weights.bin"), about.weight_names, about.weight_places))
        print(t"graph and weights ready in {tenths(seconds() - t)} s")
        self.names = about.inputs.copy()
        self.staying = Dict[String, Lent]()
        self.recorded = List[Optional[ArcPointer[Recorded]]](length=len(materialize[RECORDED]()), fill=None)

    def __deinit__(deinit self):
        _ = self.recorded^  # MAX's things before the memory that they were lent
        _ = self.model^

    def row_address(self) -> Int:
        """Where the rows of the next step's tokens belong."""
        return Int(self.rows.unsafe_ptr())

    def inputs(self, n: Int, rows: Int, ends: Int, start: Int, wanted: Int) raises -> Inputs:
        """All that the graph asks for, by the names that `Definition.inputs` in models/ gives them: the addresses of what belongs to this
        step of `n` tokens, and what stays."""
        ref m = self.model[].max[]
        var to = Inputs(m)
        for name in self.names:
            if name == "rows":
                to.lend(m, Lent(rows, [n, self.width], F32))
            elif name == "ends":
                to.lend(m, Lent(ends, [2], U32))
            elif name == "start":
                to.lend(m, Lent(start, [1], I64))
            elif name == "wanted":
                to.lend(m, Lent(wanted, [1], I64, on_host=True))
            elif name in self.staying:
                to.lend(m, self.staying[name])
            else:
                raise Error("the graph asks for ", name, ", which this engine does not know: prepare the model again")
        return to^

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
        self.gpu.synchronize()
        var ends: List[UInt32] = [0, UInt32(n)]
        self.return_n[0] = Int64(1)
        var inputs = self.inputs(n, self.row_address(), Int(ends.unsafe_ptr()), Int(self.start.unsafe_ptr()), Int(self.return_n.unsafe_ptr()))
        var made = self.model[].run(inputs, OUTPUTS)
        _ = ends^
        self.fetch(made.at[0], made.at[1], logits, 1)
        _ = made^

    def replay(mut self, slot: Int, n: Int, logits: Bool, each: Bool) raises:
        if not self.recorded[slot]:
            self.recorded[slot] = ArcPointer(Recorded(self, n))
        var r = self.recorded[slot].value()
        r[].row.enqueue_copy_from(self.rows.create_sub_buffer[DType.float32](0, n * self.width))
        r[].start.enqueue_copy_from(self.start.create_sub_buffer[DType.int64](0, 1))
        self.gpu.synchronize()
        r[].step.replay()
        self.fetch(r[].step.at[0], r[].step.at[1], logits, n, each)

    def fetch(mut self, logits: Int, token: Int, wanted: Bool, made: Int = 1, each: Bool = False) raises:
        """Waits for the GPU, and brings back what a step has made: `made` rows of logits and as many tokens. `each`: all of the rows."""
        self.model[].max[].wait()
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
