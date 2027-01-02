"""What NVIDIA's management library says about the first GPU. Asked before MAX starts, and after it only to measure
(runtime/measuring.mojo)."""

from std.ffi import OwnedDLHandle, external_call

from base.system import MIB, set_variable

comptime SPARE = 300 * MIB  # of its memory, left free for the screen and other programs
comptime CONTEXT = 200 * MIB  # what CUDA takes for itself and the kernels' code


struct Gpu(Movable):
    """The first one in the order of their places on the bus, for this library and for CUDA."""

    var lib: OwnedDLHandle
    var device: Int

    def __init__(out self) raises:
        set_variable("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # else CUDA's first one is the fastest
        self.lib = OwnedDLHandle("libnvidia-ml.so.1")
        self.device = 0
        if self.lib.call["nvmlInit_v2", Int32]() != 0:
            raise Error("NVIDIA's driver does not answer")
        var device: List[Int] = [0]
        var bad = self.lib.call["nvmlDeviceGetHandleByIndex_v2", Int32](UInt32(0), Int(device.unsafe_ptr()))
        self.device = device[0]
        if bad:
            raise Error("NVIDIA's driver finds no GPU")

    def __deinit__(deinit self):
        _ = self.lib.call["nvmlShutdown", Int32]()

    def free(self) raises -> Int:
        """Bytes of its memory that nobody uses."""
        var sizes: List[Int] = [0, 0, 0]  # all, free, used
        if self.lib.call["nvmlDeviceGetMemoryInfo", Int32](self.device, Int(sizes.unsafe_ptr())):
            raise Error("the GPU does not say how much memory is free")
        return sizes[1]

    def others(self) raises -> Int:
        """Bytes of its memory that other programs which compute on it have: those that only draw are not among them. 0 if the GPU does not say."""
        comptime MOST = 256
        comptime UNKNOWN = -1  # as NVIDIA says it
        var count: List[UInt32] = [MOST]
        var all = List[Int](length=3 * MOST, fill=0)  # each: its number, its bytes, and a part of the GPU
        if self.lib.call["nvmlDeviceGetComputeRunningProcesses_v3", Int32](self.device, Int(count.unsafe_ptr()), Int(all.unsafe_ptr())):
            return 0
        var own = Int(external_call["getpid", Int32]())
        var out = 0
        for i in range(Int(count[0])):
            if all[3 * i] & 0xFFFFFFFF != own and all[3 * i + 1] != UNKNOWN:
                out += all[3 * i + 1]
        return out

    def kind(self) raises -> String:
        """What a graph is compiled for, as MAX calls it: sm_89."""
        var major: List[Int32] = [0]
        var minor: List[Int32] = [0]
        if self.lib.call["nvmlDeviceGetCudaComputeCapability", Int32](self.device, Int(major.unsafe_ptr()), Int(minor.unsafe_ptr())):
            raise Error("the GPU does not say what it can do")
        return String("sm_", major[0], minor[0])
