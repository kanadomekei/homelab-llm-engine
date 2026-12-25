"""`product.linear`: an ordinary product with 8-bit or 4-bit weights, for the parts that are not experts."""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx
from max.gpu.host import DeviceContext
from std.memory import unsafe_stack_allocation
from std.utils import StaticTuple

from .many_tokens import TILE, TILE_ROWS, TILE_THREADS, _product_tile
from .numbers import SILU, _rounded
from .one_token import MOE_THREADS, MOE_TILE, _gemv_floats, _round
from .weights import Scales, Signed4, Weights, Whole8


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(TILE_THREADS if MANY else MOE_THREADS)))
@__name(t"product_linear_{MANY}")
def _linear_kernel[
    dtype: DType, Form: Weights, MANY: Bool
](
    y: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    x: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    whole: ImmPointer[UInt8, ImmUntrackedOrigin],
    weights: ImmPointer[UInt8, ImmUntrackedOrigin],
    scales: Scales,
    rows: Int32,
    n: Int32,
    k: Int32,
):
    var no_bias = scales.unsafe_bitcast[Float32]()
    var no_order = scales.unsafe_bitcast[UInt32]()
    comptime if MANY:
        var tiles = Int(n) // TILE
        var start = Int(block_idx.x) // tiles * TILE_ROWS
        _product_tile[Form](y, whole, _rounded(Int(k)), weights, scales, start, min(Int(rows) - start, TILE_ROWS), Int(block_idx.x) % tiles, Int(n), Int(k), no_bias, no_order)
    else:
        var unused = unsafe_stack_allocation[1, Float32, address_space=.shared]()
        _gemv_floats[Form, False](y, x, weights, scales, 0, 1, Int(block_idx.x), Int(n), Int(k), unused.unsafe_origin_cast[MutUntrackedOrigin](), no_order)


@extensibility.register("product.linear")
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
        comptime IN_4_BITS = W == DType.uint8
        comptime Form: Weights = Signed4 if IN_4_BITS else Whole8
        var scales_p = s_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
        var w_p = w_t.unsafe_ptr().as_imm().unsafe_bitcast[UInt8]().unsafe_origin_cast[ImmUntrackedOrigin]()
        comptime if IN_4_BITS:
            k = k // 9 * 16
            scales_p = w_p.unsafe_offset(n * k // 2).unsafe_bitcast[Float16]()
        var fits = Int(x_t.dim[1]()) == k and n % TILE == 0 and k % 64 == 0 and Int(whole_t.dim[0]()) == rows and Int(whole_t.dim[1]()) == _rounded(k)
        comptime if not IN_4_BITS:
            fits = fits and Int(s_t.dim[0]()) == n and Int(s_t.dim[1]()) == k // 32
        if not fits:
            raise Error("product.linear: shapes do not fit")

        def send[MANY: Bool]() raises {imm}:
            ctx.enqueue_function[_linear_kernel[D, Form, MANY]](
                y.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                x_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                whole_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                w_p,
                scales_p,
                Int32(rows), Int32(n), Int32(k),
                grid_dim=n // TILE * ((rows + TILE_ROWS - 1) // TILE_ROWS) if MANY else n // MOE_TILE, block_dim=TILE_THREADS if MANY else MOE_THREADS)

        if rows == 1:
            send[False]()
        else:
            _round[False, SILU](whole_t.unsafe_ptr(), x_t.unsafe_ptr().as_imm(), whole_t.unsafe_ptr().as_imm().unsafe_bitcast[Int32](), rows, k, _rounded(k), 0, ctx)
            send[True]()
