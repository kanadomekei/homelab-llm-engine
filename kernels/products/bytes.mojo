"""Two steps on four bytes at once, for which NVIDIA's GPUs have an instruction. Without one they are made of ordinary ones."""

from max.gpu.intrinsics import byte_permute
from std.memory import bitcast
from std.sys.info import is_nvidia_gpu

from ..nvidia.instructions import dp4a as nvidia_dp4a


@always_inline
def dp4a(a: UInt32, b: UInt32, sum: Int32) -> Int32:
    """Multiplies four pairs of signed 8-bit integers and adds them to `sum`."""
    comptime if is_nvidia_gpu():
        return nvidia_dp4a(a, b, sum)
    else:
        var pairs = bitcast[DType.int8, 4](a).cast[DType.int32]() * bitcast[DType.int8, 4](b).cast[DType.int32]()
        return sum + pairs.reduce_add()


@always_inline
def four_bytes(low: UInt32, high: UInt32, codes: UInt32) -> UInt32:
    """Four bytes of the table of eight (`low`, `high`), by the four codes in the lower 16 bits of `codes`. A code's highest bit makes it a
    0, as no byte of ours is above 127."""
    comptime if is_nvidia_gpu():
        return byte_permute(low, high, codes)
    else:
        var out = UInt32(0)
        comptime for i in range(4):
            var code = codes >> UInt32(4 * i) & 15
            var byte = (low if code & 4 == 0 else high) >> (8 * (code & 3)) & 255
            out |= (byte if code < 8 else 0) << UInt32(8 * i)
        return out
