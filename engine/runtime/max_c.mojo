"""MAX's documented C interface (max.modular.com/api/c), called from Mojo. Pointers travel as Int, which has the same size."""

from std.ffi import OwnedDLHandle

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


struct Max(Movable):
    """MAX's runtime on the first GPU."""

    var lib: OwnedDLHandle
    var status: Int
    var gpu: Int
    var host: Int
    var ctx: Int

    def __init__(out self) raises:
        self.lib = OwnedDLHandle("libmax.so")
        self.status = self.lib.call["M_newStatus", Int]()
        self.gpu = self.lib.call["M_newDevice", Int](GPU, Int32(0), self.status)
        self.host = self.lib.call["M_newDevice", Int](HOST, Int32(0), self.status)
        var config = self.lib.call["M_newRuntimeConfig", Int]()
        self.lib.call["M_runtimeConfigAddDevice"](config, self.host)
        self.lib.call["M_runtimeConfigAddDevice"](config, self.gpu)
        self.ctx = self.lib.call["M_newRuntimeContext", Int](config, self.status)
        self.check("starting MAX")

    def check(self, what: String) raises:
        if self.lib.call["M_isError", Int32](self.status) != 0:
            var text = List[UInt8]()
            var address = self.lib.call["M_getError", Int](self.status)
            while len(text) < 1000 and at(address)[unsafe_offset=len(text)] != 0:
                text.append(at(address)[unsafe_offset=len(text)])
            raise Error(what, ": ", StringSpan(unsafe_from_utf8=text))

    def wait(self) raises:
        """Until the GPU has done all that MAX gave it. Work from Mojo's own DeviceContext is not in the same queue."""
        self.lib.call["M_synchronizeDevice"](self.gpu, self.status)
        self.check("the GPU")

    def open(self, path: String, names: List[String], addresses: List[Int]) raises -> Int:
        """Loads a compiled graph (.mef), copies its weights to VRAM, and gets it ready to run. The weights must stay where they are."""
        var texts = List[List[UInt8]]()
        var name_at = List[Int]()
        for name in names:
            texts.append(zero(name))
        for text in texts:
            name_at.append(Int(text.unsafe_ptr()))
        var given = addresses.copy()
        var weights = self.lib.call["M_newWeightsRegistry", Int](Int(name_at.unsafe_ptr()), Int(given.unsafe_ptr()), len(names), self.status)
        self.check("naming the weights")
        var config = self.lib.call["M_newCompileConfig", Int]()
        var z = zero(path)
        self.lib.call["M_setModelPath"](config, Int(z.unsafe_ptr()))
        var configs = [config]
        var compiled = self.lib.call["M_compileModelSync", Int](self.ctx, Int(configs.unsafe_ptr()), self.status)
        self.check("opening the graph")
        var model = self.lib.call["M_initModel", Int](self.ctx, compiled, weights, self.status)
        self.check("loading the weights")
        self.lib.call["M_waitForModel"](model, self.status)
        self.check("loading the weights")
        _ = texts^
        _ = name_at^
        _ = given^
        _ = z^
        _ = configs^
        return model


struct Inputs(Movable):
    """What a step is given, by the names input0, input1... Everything lent must stay where it is until the step is over."""

    var map: Int
    var count: Int

    def __init__(out self, m: Max):
        self.map = m.lib.call["M_newAsyncTensorMap", Int](m.ctx)
        self.count = 0

    def lend(mut self, m: Max, address: Int, var shape: List[Int], dtype: Int32, on_host: Bool = False) raises:
        """The next input."""
        var z = zero(String("input", self.count))
        var spec = m.lib.call["M_newTensorSpec", Int](Int(shape.unsafe_ptr()), Int64(len(shape)), dtype, Int(z.unsafe_ptr()), m.host if on_host else m.gpu)
        m.lib.call["M_borrowTensorInto"](self.map, address, spec, m.status)
        m.lib.call["M_freeTensorSpec"](spec)
        _ = shape^
        _ = z^
        m.check(String("input ", self.count))
        self.count += 1

    def tensors(self, m: Max) raises -> List[Int]:
        """Every input on its own, as recording a step wants them."""
        var out = List[Int]()
        for i in range(self.count):
            out.append(tensor(m, self.map, String("input", i)))
        return out^

    def free(self, m: Max):
        m.lib.call["M_freeAsyncTensorMap"](self.map)


def tensor(m: Max, map: Int, name: String) raises -> Int:
    var z = zero(name)
    var t = m.lib.call["M_getTensorByNameFrom", Int](map, Int(z.unsafe_ptr()), m.status)
    _ = z^
    m.check(name)
    return t


def data(m: Max, tensor: Int) -> Int:
    return m.lib.call["M_getTensorData", Int](tensor)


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
