"""MAX's documented C interface (max.modular.com/api/c), called from Mojo. MAX's own things, and what stays longer than
a call, are addresses as Int, which has the same size.

What MAX gives us must be given back. Every such thing is an `Owned` here, which does that by itself, also when a step fails half-way. What it
was made from has to live longer, so `Model` holds on to `Max`, and `Recording` to `Model`.
"""

from std.ffi import default_rtld, OwnedDLHandle, RTLD, external_call
from std.memory import ArcPointer

from base.system import *

comptime FP8 = Int32(75)  # M_FLOAT8_E4M3FN
comptime BF16 = Int32(80)
comptime F32 = Int32(81)  # M_Dtype
comptime U8 = Int32(134)
comptime U32 = Int32(138)
comptime I32 = Int32(139)
comptime I64 = Int32(141)
comptime HOST = Int32(0)  # M_DeviceType
comptime GPU = Int32(1)
comptime Library = ArcPointer[OwnedDLHandle]


def allow(bytes: Int):
    """How much of the GPU's memory MAX may take. It must be said before MAX starts."""
    comptime MANAGER = "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_"
    set_variable(MANAGER + "SIZE", String(bytes))
    set_variable(MANAGER + "VMM_PAGE_MB", "2")  # it takes memory in pieces of this size


struct Owned[give_back: StaticString](Movable):
    """Something of MAX's that belongs to us until `give_back` is called with it."""

    var address: Int
    var lib: Library

    def __init__(out self, lib: Library, address: Int):
        self.address = address
        self.lib = lib

    def __deinit__(deinit self):
        if self.address:
            self.lib[].call[Self.give_back](self.address)


comptime MaxTensor = Owned["M_freeTensor"]
comptime TensorMap = Owned["M_freeAsyncTensorMap"]


struct Max(Movable):
    """MAX's runtime on the first GPU."""

    var lib: Library
    var status: Owned["M_freeStatus"]
    var gpu: Owned["M_freeDevice"]
    var host: Owned["M_freeDevice"]
    var ctx: Owned["M_freeRuntimeContext"]

    def __init__(out self) raises:
        self.lib = Library(OwnedDLHandle("libmax.so", default_rtld | RTLD.NODELETE))  # its threads outlive all that we give back
        self.status = Owned["M_freeStatus"](self.lib, self.lib[].call["M_newStatus", Int]())
        self.gpu = Owned["M_freeDevice"](self.lib, self.lib[].call["M_newDevice", Int](GPU, Int32(0), self.status.address))
        check(self.lib, self.status, "the GPU")
        self.host = Owned["M_freeDevice"](self.lib, self.lib[].call["M_newDevice", Int](HOST, Int32(0), self.status.address))
        var config = Owned["M_freeRuntimeConfig"](self.lib, self.lib[].call["M_newRuntimeConfig", Int]())
        self.lib[].call["M_runtimeConfigAddDevice"](config.address, self.host.address)
        self.lib[].call["M_runtimeConfigAddDevice"](config.address, self.gpu.address)
        self.ctx = Owned["M_freeRuntimeContext"](self.lib, self.lib[].call["M_newRuntimeContext", Int](config.address, self.status.address))
        check(self.lib, self.status, "starting MAX")
        _ = config^

    def __deinit__(deinit self):
        _ = self.ctx^  # before the devices that it is for

    def check(self, what: String) raises:
        """Whether the last call has worked."""
        check(self.lib, self.status, what)

    def wait(self) raises:
        """Until the GPU has done all that MAX gave it. Work from Mojo's own DeviceContext is not in the same queue."""
        self.lib[].call["M_synchronizeDevice"](self.gpu.address, self.status.address)
        self.check("the GPU")

    def tensor(self, map: TensorMap, name: String) raises -> MaxTensor:
        """One of a map. It has only borrowed the numbers: the map must stay as long as they are used."""
        var z = zero(name)
        var out = MaxTensor(self.lib, self.lib[].call["M_getTensorByNameFrom", Int](map.address, z.unsafe_ptr(), self.status.address))
        self.check(name)
        return out^

    def data(self, tensor: MaxTensor) -> Int:
        """The address of its numbers."""
        return self.lib[].call["M_getTensorData", Int](tensor.address)


def check(lib: Library, status: Owned["M_freeStatus"], what: String) raises:
    if lib[].call["M_isError", Int32](status.address) != 0:
        var text = List[UInt8]()
        var address = lib[].call["M_getError", Int](status.address)
        while len(text) < 1000 and at(address)[unsafe_offset=len(text)] != 0:
            text.append(at(address)[unsafe_offset=len(text)])
        raise Error(what, ": ", StringSpan(unsafe_from_utf8=text))


struct Lent(Copyable, Movable):
    """Memory of ours that a step reads or writes. It must stay where it is until the step is over."""

    var address: Int
    var shape: List[Int]
    var dtype: Int32
    var on_host: Bool

    def __init__(out self, address: Int, var shape: List[Int], dtype: Int32, on_host: Bool = False):
        self.address = address
        self.shape = shape^
        self.dtype = dtype
        self.on_host = on_host


struct Inputs(Movable):
    """What a step is given, by the names input0, input1..."""

    var map: TensorMap
    var count: Int

    def __init__(out self, m: Max):
        self.map = TensorMap(m.lib, m.lib[].call["M_newAsyncTensorMap", Int](m.ctx.address))
        self.count = 0

    def lend(mut self, m: Max, x: Lent) raises:
        """The next input."""
        var z = zero(String("input", self.count))
        ref device = m.host if x.on_host else m.gpu
        var spec = Owned["M_freeTensorSpec"](
            m.lib, m.lib[].call["M_newTensorSpec", Int](Int(x.shape.unsafe_ptr()), Int64(len(x.shape)), x.dtype, Int(z.unsafe_ptr()), device.address)
        )
        m.lib[].call["M_borrowTensorInto"](self.map.address, x.address, spec.address, m.status.address)
        _ = spec^  # MAX does not say how long it reads these two
        _ = z^
        m.check(String("input ", self.count))
        self.count += 1


struct Made(Movable):
    """What a step has made."""

    var map: TensorMap
    var tensors: List[MaxTensor]
    var at: List[Int]  # the addresses of their numbers

    def __init__(out self, m: Max, var map: TensorMap, count: Int) raises:
        self.map = map^
        self.tensors = List[MaxTensor]()
        self.at = List[Int]()
        for i in range(count):
            self.tensors.append(m.tensor(self.map, String("output", i)))
            self.at.append(m.data(self.tensors[i]))

    def __deinit__(deinit self):
        _ = self.tensors^


struct Model(Movable):
    """A compiled graph (.mef) with its weights in VRAM, ready to run."""

    var max: ArcPointer[Max]
    var weights: Mapped  # the file they came from: MAX has only borrowed it
    var registry: Owned["M_freeWeightsRegistry"]
    var compiled: Int
    var graph: Owned["M_freeModel"]

    def __init__(out self, max: ArcPointer[Max], path: String, var weights: Mapped, names: List[String], places: List[Int]) raises:
        """The weight `names[i]` begins at the byte `places[i]` of `weights`."""
        ref m = max[]
        ref lib = m.lib[]
        var texts = [zero(name) for name in names]
        var name_at = [Int(text.unsafe_ptr()) for text in texts]
        var given = [weights.address + place for place in places]
        self.max = max
        self.weights = weights^
        self.registry = Owned["M_freeWeightsRegistry"](
            m.lib, lib.call["M_newWeightsRegistry", Int](Int(name_at.unsafe_ptr()), Int(given.unsafe_ptr()), len(names), m.status.address)
        )
        _ = texts^
        _ = name_at^
        _ = given^
        m.check("naming the weights")
        var z = zero(path)
        var config = [lib.call["M_newCompileConfig", Int]()]  # `M_compileModelSync` takes it from us
        lib.call["M_setModelPath"](config[0], Int(z.unsafe_ptr()))
        self.compiled = lib.call["M_compileModelSync", Int](m.ctx.address, Int(config.unsafe_ptr()), m.status.address)
        _ = z^  # it is read while the graph is opened
        _ = config^
        m.check("opening the graph")
        self.graph = Owned["M_freeModel"](
            m.lib, lib.call["M_initModel", Int](m.ctx.address, self.compiled, self.registry.address, m.status.address)
        )
        m.check("loading the weights")
        lib.call["M_waitForModel"](self.graph.address, m.status.address)
        m.check("loading the weights")

    def __deinit__(deinit self):
        _ = self.graph^  # each before what it was made from
        _ = self.registry^
        _ = self.weights^

    def run(self, inputs: Inputs, outputs: Int) raises -> Made:
        """One step, from the CPU. It has so many `outputs`."""
        ref m = self.max[]
        var map = TensorMap(m.lib, m.lib[].call["M_executeModelSync", Int](m.ctx.address, self.graph.address, inputs.map.address, m.status.address))
        m.check("reading")
        return Made(m, map^, outputs)


struct Recording(Movable):
    """A step that the GPU can repeat without the CPU. All that goes in and comes out stays at its address."""

    var model: ArcPointer[Model]
    var key: List[UInt64]
    var inputs: Inputs
    var given: List[MaxTensor]
    var given_at: List[Int]
    var made: List[MaxTensor]
    var at: List[Int]  # the addresses of what it makes

    def __init__(out self, model: ArcPointer[Model], key: Int, var inputs: Inputs) raises:
        """No other recording of the model may have the same `key`."""
        ref m = model[].max[]
        self.model = model
        self.key = [UInt64(key)]
        self.inputs = inputs^
        self.given = List[MaxTensor]()
        self.given_at = List[Int]()
        for i in range(self.inputs.count):
            self.given.append(m.tensor(self.inputs.map, String("input", i)))
            self.given_at.append(self.given[i].address)
        self.made = List[MaxTensor]()
        self.at = List[Int]()
        var count = [0]
        var made = m.lib[].call["M_captureModelSync", Int](
            m.ctx.address, model[].graph.address, Int(self.key.unsafe_ptr()), 1, Int(self.given_at.unsafe_ptr()), len(self.given), Int(count.unsafe_ptr()), m.status.address
        )
        m.check("recording a step")
        for i in range(count[0]):
            self.made.append(MaxTensor(m.lib, Int(peek[DType.int64](made, i))))
            self.at.append(m.data(self.made[i]))
        external_call["free", NoneType](made)

    def __deinit__(deinit self):
        ref m = self.model[].max[]
        m.lib[].call["M_releaseCapturedGraphs"](m.ctx.address, self.model[].graph.address, Int(self.key.unsafe_ptr()), 1, m.status.address)
        _ = self.made^
        _ = self.given^
        _ = self.inputs^
        _ = self.key^

    def replay(self) raises:
        ref m = self.model[].max[]
        m.lib[].call["M_replayModelSync"](
            m.ctx.address, self.model[].graph.address, Int(self.key.unsafe_ptr()), 1, Int(self.given_at.unsafe_ptr()), len(self.given), m.status.address
        )
        m.check("writing")
