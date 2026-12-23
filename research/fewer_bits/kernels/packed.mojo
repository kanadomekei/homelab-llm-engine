"""Matrix times vector with weights stored in fewer bits. The same method as `_gemv_block` in engine/gpu. For timing only."""

import extensibility
import max.gpu.primitives.warp as warp
from extensibility import MutableInput, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.sync import barrier
from std.memory import unsafe_stack_allocation
from std.utils import StaticTuple

comptime THREADS = 128
comptime TILE = 32  # output values per block
comptime WARPS = THREADS // 32
comptime USED = 8  # experts per call


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS)))
@__name(t"packed_gemv_{FORMAT}")
def _kernel[
    FORMAT: Int  # 0: bf16; 1: 8 bits, a scale per row; 2: 8 bits, a scale per 32; 3: 4 bits, a scale per 32
](
    y: MutPointer[Float32, MutUntrackedOrigin],
    x: MutPointer[Float32, MutUntrackedOrigin],
    weights: MutPointer[UInt8, MutUntrackedOrigin],
    scales: MutPointer[Float16, MutUntrackedOrigin],
    n_arg: Int32,
    k_arg: Int32,
    first: Int32,
    pool: Int32,
):
    comptime VEC = 8 if FORMAT == 0 else (32 if FORMAT == 3 else 16)  # weights in 16 bytes
    var n = Int(n_arg)
    var k = Int(k_arg)
    var tid = Int(thread_idx.x)
    var which = Int(block_idx.x) // (n // TILE)
    var n0 = Int(block_idx.x) % (n // TILE) * TILE
    var row0 = (Int(first) + which) % Int(pool) * n + n0
    var sums = unsafe_stack_allocation[WARPS * TILE, Float32, address_space=.shared]()
    var acc = SIMD[DType.float32, TILE](0)
    for k0 in range(tid * VEC, k, THREADS * VEC):
        var v = x.unsafe_offset(k0).unsafe_load[width=VEC, alignment=16]()
        comptime for j in range(TILE):
            var at = (row0 + j) * k + k0
            var part = Float32(0)
            comptime if FORMAT == 0:
                var w = weights.unsafe_bitcast[BFloat16]().unsafe_offset(at).unsafe_load[width=VEC, alignment=16]().cast[DType.float32]()
                comptime for i in range(VEC):
                    part += v[i] * w[i]
            elif FORMAT == 3:
                var b = weights.unsafe_offset(at // 2).unsafe_load[width=16, alignment=16]().cast[DType.int32]()
                comptime for i in range(16):
                    part += v[i] * Float32((b[i] & 15) - 8) + v[i + 16] * Float32((b[i] >> 4) - 8)
            else:
                var w = weights.unsafe_bitcast[Int8]().unsafe_offset(at).unsafe_load[width=VEC, alignment=16]().cast[DType.float32]()
                comptime for i in range(VEC):
                    part += v[i] * w[i]
            comptime if FORMAT >= 2:
                part *= scales.unsafe_load[width=1](at // 32).cast[DType.float32]()
            acc[j] += part
    comptime for j in range(TILE):
        var total = warp.sum(acc[j])
        if tid % 32 == 0:
            sums[unsafe_offset=tid // 32 * TILE + j] = total
    barrier()
    if tid < TILE:
        var total = Float32(0)
        for w in range(WARPS):
            total += sums[unsafe_offset=w * TILE + tid]
        comptime if FORMAT == 1:
            total *= scales.unsafe_load[width=1](row0 + tid).cast[DType.float32]()
        y[unsafe_offset=which * n + n0 + tid] = total


@extensibility.register("packed.gemv")
struct Packed:
    """Computes `USED` experts, starting at expert `first`, for one token. `shape` is [n, k, experts in the pool]."""

    @staticmethod
    def execute[FORMAT: Int](
        y: Some[MutableInput & Tensor],
        x: Some[MutableInput & Tensor],
        weights: Some[MutableInput & Tensor],
        scales: Some[MutableInput & Tensor],
        n: UInt32,
        k: UInt32,
        pool: UInt32,
        first: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(weights), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        ctx.enqueue_function[_kernel[FORMAT]](
            y.to_tile_tensor[.float32]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            x.to_tile_tensor[.float32]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            weights.to_tile_tensor[.uint8]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            scales.to_tile_tensor[.float16]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            Int32(Int(n)), Int32(Int(k)), Int32(Int(first)), Int32(Int(pool)),
            grid_dim=USED * (Int(n) // TILE), block_dim=THREADS)
