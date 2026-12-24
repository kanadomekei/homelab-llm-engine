"""`expert_cache.linear`: an ordinary product with 8-bit or 4-bit weights, for the parts that are not experts."""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx
from max.gpu.host import DeviceContext
from std.memory import unsafe_stack_allocation
from std.utils import StaticTuple

from .product import MOE_THREADS, MOE_TILE, SHARED_ROWS, SILU, _gemv_block, _gemv_whole, _round, _rounded

comptime LINEAR_ROWS = 8  # tokens per block


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MOE_THREADS)))
@__name(t"expert_cache_linear_{ROWS}")
def _linear_kernel[
    dtype: DType, W: DType, ROWS: Int
](
    y: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    x: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    whole: ImmPointer[UInt8, ImmUntrackedOrigin],
    weights: ImmPointer[Scalar[W], ImmUntrackedOrigin],
    scales: ImmPointer[Float16, ImmUntrackedOrigin],
    rows: Int32,
    n: Int32,
    k: Int32,
):
    var unused = unsafe_stack_allocation[1, Float32, address_space=.shared]()
    var ready = unused.unsafe_origin_cast[MutUntrackedOrigin]()
    var tiles = Int(n) // MOE_TILE
    var tile = Int(block_idx.x) % tiles
    var start = Int(block_idx.x) // tiles * LINEAR_ROWS
    var mine = min(Int(rows) - start, LINEAR_ROWS)
    comptime if W == DType.uint8 and ROWS > 1:
        _gemv_whole(y, whole, _rounded(Int(k)), weights.unsafe_bitcast[UInt8](), start, mine, tile, Int(n), Int(k), scales.unsafe_bitcast[Float32]())
    elif W == DType.uint8:
        _gemv_block[ROWS, False](y, x, weights, weights.unsafe_offset(Int(n) * Int(k) // 2).unsafe_bitcast[Float16](), start, mine, tile, Int(n), Int(k), ready)
    else:
        _gemv_block[ROWS, False](y, x, weights, scales, start, mine, tile, Int(n), Int(k), ready)


@extensibility.register("expert_cache.linear")
struct ExpertCacheLinear:
    """An ordinary product by the experts' method: `x` [tokens, k], 8-bit `weights` [n, k], `scales` [n, k / 32].

    4-bit weights are [n, k * 9 / 16] bytes with the scales inside, as for the experts, and `scales` is not read.
    `whole` is working space for them: k * 5 / 4 bytes a token.
    """

    @staticmethod
    def execute(
        y: Some[Output & Tensor],
        whole: Some[Output & Tensor],
        x: Some[Input & Tensor],
        weights: Some[Input & Tensor],
        scales: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(whole), TileTensorable)
        comptime assert conforms_to(type_of(weights), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime D = type_of(x).dtype
        comptime W = type_of(weights).dtype
        comptime assert W == DType.int8 or W == DType.uint8, "the weights must be 8-bit whole numbers or packed 4-bit ones"
        var x_t = x.to_tile_tensor[D]()
        var w_t = weights.to_tile_tensor[W]()
        var s_t = scales.to_tile_tensor[.float16]()
        var whole_t = whole.to_tile_tensor[.uint8]()
        var rows = Int(x_t.dim[0]())
        var n = Int(w_t.dim[0]())
        var k = Int(w_t.dim[1]())
        comptime if W == DType.uint8:
            k = k // 9 * 16
        var fits = Int(x_t.dim[1]()) == k and n % MOE_TILE == 0 and k % 32 == 0
        comptime if W == DType.int8:
            fits = fits and Int(s_t.dim[0]()) == n and Int(s_t.dim[1]()) == k // 32
        else:
            fits = fits and k % 64 == 0 and Int(whole_t.dim[0]()) == rows and Int(whole_t.dim[1]()) == _rounded(k)
        if not fits:
            raise Error("expert_cache.linear: shapes do not fit")

        def send[ROWS: Int]() raises {imm}:
            ctx.enqueue_function[_linear_kernel[D, W, ROWS]](
                y.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                x_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                whole_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                w_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                s_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                Int32(rows), Int32(n), Int32(k),
                grid_dim=n // MOE_TILE * ((rows + LINEAR_ROWS - 1) // LINEAR_ROWS), block_dim=MOE_THREADS)

        if rows == 1:
            send[1]()
        else:
            comptime if W == DType.uint8:
                _round[False, SILU](whole_t.unsafe_ptr(), x_t.unsafe_ptr().as_imm(), whole_t.unsafe_ptr().as_imm().unsafe_bitcast[Int32](), rows, k, _rounded(k), 0, ctx)
            send[SHARED_ROWS]()
