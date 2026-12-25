"""`expert_cache.linear`: an ordinary product with 8-bit or 4-bit weights, for the parts that are not experts."""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx
from max.gpu.host import DeviceContext
from std.memory import unsafe_stack_allocation
from std.utils import StaticTuple

from .product import MOE_THREADS, MOE_TILE, SHARED_ROWS, _gemv_block, _round
from .numbers import SILU, _rounded
from .tiles import TILE, TILE_ROWS, TILE_THREADS, _product_tile


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MOE_THREADS if ROWS == 1 else TILE_THREADS)))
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
    comptime BITS = 4 if W == DType.uint8 else 8
    var inside = weights.unsafe_offset(Int(n) * Int(k) // 2 if BITS == 4 else 0).unsafe_bitcast[Float16]()
    var by = inside if BITS == 4 else scales
    comptime if ROWS > 1:
        var tiles = Int(n) // TILE
        var start = Int(block_idx.x) // tiles * TILE_ROWS
        _product_tile[BITS](y, whole, _rounded(Int(k)), weights.unsafe_bitcast[UInt8](), by, start, min(Int(rows) - start, TILE_ROWS), Int(block_idx.x) % tiles, Int(n), Int(k), by.unsafe_bitcast[Float32](), by.unsafe_bitcast[UInt32]())
    else:
        var unused = unsafe_stack_allocation[1, Float32, address_space=.shared]()
        _gemv_block[1, False](y, x, weights, by, 0, 1, Int(block_idx.x), Int(n), Int(k), unused.unsafe_origin_cast[MutUntrackedOrigin](), by.unsafe_bitcast[UInt32]())


@extensibility.register("expert_cache.linear")
struct ExpertCacheLinear:
    """An ordinary product by the experts' method: `x` [tokens, k], 8-bit `weights` [n, k], `scales` [n, k / 32].

    4-bit weights are [n, k * 9 / 16] bytes with the scales inside, as for the experts, and `scales` is not read.
    `whole` is working space: k * 5 / 4 bytes a token.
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
        var fits = Int(x_t.dim[1]()) == k and n % TILE == 0 and k % 64 == 0 and Int(whole_t.dim[0]()) == rows and Int(whole_t.dim[1]()) == _rounded(k)
        comptime if W == DType.int8:
            fits = fits and Int(s_t.dim[0]()) == n and Int(s_t.dim[1]()) == k // 32
        if not fits:
            raise Error("expert_cache.linear: shapes do not fit")

        def send[ROWS: Int]() raises {imm}:
            var blocks = n // MOE_TILE if ROWS == 1 else n // TILE * ((rows + TILE_ROWS - 1) // TILE_ROWS)
            ctx.enqueue_function[_linear_kernel[D, W, ROWS]](
                y.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                x_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                whole_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                w_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                s_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                Int32(rows), Int32(n), Int32(k),
                grid_dim=blocks, block_dim=MOE_THREADS if ROWS == 1 else TILE_THREADS)

        if rows == 1:
            send[1]()
        else:
            _round[False, SILU](whole_t.unsafe_ptr(), x_t.unsafe_ptr().as_imm(), whole_t.unsafe_ptr().as_imm().unsafe_bitcast[Int32](), rows, k, _rounded(k), 0, ctx)
            send[SHARED_ROWS]()
