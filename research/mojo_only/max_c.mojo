"""MAX's documented C interface (max.modular.com/api/c), called from Mojo. Pointers travel as Int, which has the same size."""
from std.ffi import OwnedDLHandle

comptime F32 = Int32(81)
comptime HOST = Int32(0)
comptime GPU = Int32(1)


def zero(text: String) -> List[UInt8]:
    """The text as C wants it. Keep it (`_ = z^`) until the call is over: Mojo frees values after their last use, and an Int is no use."""
    var out = List[UInt8](text.as_bytes())
    out.append(0)
    return out^


struct Max(Movable):
    var lib: OwnedDLHandle
    var status: Int
    var dev: Int
    var host: Int
    var ctx: Int

    def __init__(out self, kind: Int32) raises:
        self.lib = OwnedDLHandle("/opt/venv/lib/libmax.so")
        self.status = self.lib.call["M_newStatus", Int]()
        self.dev = self.lib.call["M_newDevice", Int](kind, Int32(0), self.status)
        self.host = self.lib.call["M_newDevice", Int](HOST, Int32(0), self.status)
        var config = self.lib.call["M_newRuntimeConfig", Int]()
        if kind != HOST:
            self.lib.call["M_runtimeConfigAddDevice"](config, self.host)
        self.lib.call["M_runtimeConfigAddDevice"](config, self.dev)
        self.ctx = self.lib.call["M_newRuntimeContext", Int](config, self.status)
        self.check("context")

    def text(self, at: Int) raises -> String:
        var out = String()
        var i = 0
        while i < 400:
            var c = Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=at + i)[]
            if c == 0:
                break
            out += chr(Int(c))
            i += 1
        return out

    def check(self, what: String) raises:
        if self.lib.call["M_isError", Int32](self.status) != 0:
            raise Error(what, ": ", self.text(self.lib.call["M_getError", Int](self.status)))

    def open(self, var path: String, registry: Int = 0) raises -> Int:
        """Loads a compiled graph (.mef) and gets it ready to run."""
        var config = self.lib.call["M_newCompileConfig", Int]()
        var z = zero(path)
        self.lib.call["M_setModelPath"](config, Int(z.unsafe_ptr()))
        _ = z^
        var configs = [config]
        var compiled = self.lib.call["M_compileModelSync", Int](self.ctx, Int(configs.unsafe_ptr()), self.status)
        _ = configs^
        self.check("compile")
        var model = self.lib.call["M_initModel", Int](self.ctx, compiled, registry, self.status)
        self.check("init")
        self.lib.call["M_waitForModel"](model, self.status)
        self.check("wait")
        return model

    def lend(self, map: Int, var name: String, data: Int, var shape: List[Int64], dtype: Int32, on_host: Bool = False) raises:
        var z = zero(name)
        var spec = self.lib.call["M_newTensorSpec", Int](Int(shape.unsafe_ptr()), Int64(len(shape)), dtype, Int(z.unsafe_ptr()), self.host if on_host else self.dev)
        _ = shape^
        _ = z^
        self.lib.call["M_borrowTensorInto"](map, data, spec, self.status)
        self.check("lend " + name)

    def of(self, map: Int, var name: String) raises -> Int:
        var z = zero(name)
        var t = self.lib.call["M_getTensorByNameFrom", Int](map, Int(z.unsafe_ptr()), self.status)
        _ = z^
        self.check("tensor " + name)
        return t
