"""Hardware-specific GPU instructions for matrix products, isolated behind `comptime if` target checks.

Keeping all NVIDIA inline PTX here leaves `weights.mojo`, `one_token.mojo` and `many_tokens.mojo` target-neutral:
supporting another GPU architecture means adding a `comptime if` branch in this file alone.
"""

from max.gpu.intrinsics import byte_permute
from std.memory import bitcast
from std.sys import _RegisterPackType, inlined_assembly
from std.sys.info import is_nvidia_gpu


@always_inline
def dp4a_s8(a: UInt32, b: UInt32, sum: Int32) -> Int32:
    """Multiplies four pairs of signed 8-bit integers and adds them to `sum`."""
    comptime if is_nvidia_gpu():
        return inlined_assembly["dp4a.s32.s32 $0, $1, $2, $3;", Int32, constraints="=r,r,r,r", has_side_effect=False](a, b, sum)
    else:
        var va = bitcast[DType.int8, 4](a).cast[DType.int32]()
        var vb = bitcast[DType.int8, 4](b).cast[DType.int32]()
        return sum + (va * vb).reduce_add()


@always_inline
def mma_s8(a: SIMD[DType.uint32, 4], b: SIMD[DType.uint32, 2]) -> SIMD[DType.int32, 4]:
    """[16, 32] times [32, 8] in signed 8-bit integers, by a whole warp."""
    comptime assert is_nvidia_gpu(), "mma_s8: add a branch for this GPU architecture in kernels/products/arch.mojo"
    var r = inlined_assembly[
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        _RegisterPackType[Int32, Int32, Int32, Int32],
        constraints="=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r",
        has_side_effect=False,
    ](a[0], a[1], a[2], a[3], b[0], b[1], Int32(0), Int32(0), Int32(0), Int32(0))
    return SIMD[DType.int32, 4](r[0], r[1], r[2], r[3])


@always_inline
def prmt_mxfp4(low: UInt32, high: UInt32, codes: UInt32) -> UInt32:
    """Selects four bytes from the 8-byte table (`low`, `high`) using the low 16 bits of `codes`; bit 3 (sign) yields 0."""
    return byte_permute(low, high, codes)
