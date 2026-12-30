"""Instructions of NVIDIA's GPUs that Mojo has no name for."""

from std.sys import _RegisterPackType, inlined_assembly
from std.sys.info import is_nvidia_gpu


@always_inline
def dp4a(a: UInt32, b: UInt32, sum: Int32) -> Int32:
    """Multiplies four pairs of signed 8-bit integers and adds them to `sum`."""
    return inlined_assembly["dp4a.s32.s32 $0, $1, $2, $3;", Int32, constraints="=r,r,r,r", has_side_effect=False](a, b, sum)


@always_inline
def mma_s8(a: SIMD[DType.uint32, 4], b: SIMD[DType.uint32, 2]) -> SIMD[DType.int32, 4]:
    """[16, 32] times [32, 8] in signed 8-bit integers, by a whole warp."""
    comptime assert is_nvidia_gpu(), "there are no products of many tokens for this maker's GPUs yet: see kernels/device/"
    var r = inlined_assembly[
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        _RegisterPackType[Int32, Int32, Int32, Int32],
        constraints="=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r",
        has_side_effect=False,
    ](a[0], a[1], a[2], a[3], b[0], b[1], Int32(0), Int32(0), Int32(0), Int32(0))
    return SIMD[DType.int32, 4](r[0], r[1], r[2], r[3])


@always_inline
def unknown(n: Int) -> Int:
    """The same number, but the compiler does not know it."""
    return Int(inlined_assembly["mov.b32 $0, $1;", Int32, constraints="=r,r", has_side_effect=False](Int32(n)))
