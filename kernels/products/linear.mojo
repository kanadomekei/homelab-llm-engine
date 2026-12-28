"""`product.linear`: an ordinary product with 8-bit or 4-bit weights, for the parts that are not experts."""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from extensibility.workspace import Workspace
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx
from max.gpu.host import DeviceContext
from std.memory import unsafe_stack_allocation
from std.utils import StaticTuple

from ..pointers import as_imm, mut_ptr, ws_mut
from ..device import TILE, TILE_ROWS, TILE_THREADS, _product_tile
from .numbers import SILU, _rounded
from .one_token import MOE_THREADS, MOE_TILE, _gemv_floats, _round
from .weights import Scales, Signed4, Weights, Whole8, _packed


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(TILE_THREADS if MANY else MOE_THREADS)))
@__name(t"product_linear_{MANY}")
def _linear_kernel[
    dtype: DType, Form: Weights, MANY: Bool, N: Int, K: Int
](
    y: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    x: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    whole: ImmPointer[UInt8, ImmUntrackedOrigin],
    weights: ImmPointer[UInt8, ImmUntrackedOrigin],
    scales: Scales,
    rows: Int32,
):
    var no_bias = scales.unsafe_bitcast[Float32]()
    var no_order = scales.unsafe_bitcast[UInt32]()
    comptime if MANY:
        var tiles = N // TILE
        var start = Int(block_idx.x) // tiles * TILE_ROWS
        _product_tile[Form](y, whole, _rounded(K), weights, scales, start, min(Int(rows) - start, TILE_ROWS), Int(block_idx.x) % tiles, N, K, no_bias, no_order)
    else:
        var unused = unsafe_stack_allocation[1, Float32, address_space=.shared]()
        _gemv_floats[Form, False](y, x, weights, scales, 0, 1, Int(block_idx.x), N, K, unused.unsafe_origin_cast[MutUntrackedOrigin](), no_order)


@extensibility.register("product.linear")
struct ProductLinear:
    """An ordinary product by the experts' method: `x` [tokens, K], 8-bit `weights` [N, K], `scales` [N, K / 32].

    4-bit weights are [N, K * 9 / 16] bytes with the scales inside, as for the experts, and `scales` is not read.
    `whole` is working space: K * 5 / 4 bytes a token.
    N and K are known when the graph is made, so each matrix gets a kernel for its size, which is faster.
    """

    @staticmethod
    def workspace_size[N: Int, K: Int](
        x: Some[Tensor],
        weights: Some[Tensor],
        scales: Some[Tensor],
    ) -> Int:
        return Int(x.shape()[0].value()) * _rounded(K)

    @staticmethod
    def execute[N: Int, K: Int](
        y: Some[Output & Tensor],
        x: Some[Input & Tensor],
        weights: Some[Input & Tensor],
        scales: Some[Input & Tensor],
        ws: Some[Workspace],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(weights), TileTensorable)
        comptime assert conforms_to(type_of(scales), TileTensorable)
        comptime D = type_of(x).dtype
        comptime W = type_of(weights).dtype
        comptime assert W == DType.int8 or W == DType.uint8, "the weights must be 8-bit whole numbers or packed 4-bit ones"
        var x_t = x.to_tile_tensor[D]()
        var w_t = weights.to_tile_tensor[W]()
        var s_t = scales.to_tile_tensor[.float16]()
        var rows = Int(x_t.dim[0]())
        comptime IN_4_BITS = W == DType.uint8
        comptime Form: Weights = Signed4 if IN_4_BITS else Whole8
        var scales_p = as_imm(s_t.unsafe_ptr())
        var w_p = as_imm(w_t.unsafe_ptr()).unsafe_bitcast[UInt8]()
        comptime if IN_4_BITS:
            scales_p = w_p.unsafe_offset(N * K // 2).unsafe_bitcast[Float16]()
        comptime assert N % TILE == 0 and K % 64 == 0, "product.linear: this size of matrix does not work"
        var fits = Int(x_t.dim[1]()) == K and Int(w_t.dim[0]()) == N and Int(w_t.dim[1]()) == (_packed(K) if IN_4_BITS else K)
        comptime if not IN_4_BITS:
            fits = fits and Int(s_t.dim[0]()) == N and Int(s_t.dim[1]()) == K // 32
        if not fits:
            raise Error("product.linear: shapes do not fit")
        var whole_p = ws_mut[.uint8](ws, rows * _rounded(K))

        def send[MANY: Bool]() raises {imm}:
            ctx.enqueue_function[_linear_kernel[D, Form, MANY, N, K]](
                mut_ptr[D](y),
                as_imm(x_t.unsafe_ptr()),
                whole_p.as_imm(),
                w_p,
                scales_p,
                Int32(rows),
                grid_dim=N // TILE * ((rows + TILE_ROWS - 1) // TILE_ROWS) if MANY else N // MOE_TILE, block_dim=TILE_THREADS if MANY else MOE_THREADS)

        if rows == 1:
            send[False]()
        else:
            _round[False, SILU, K](whole_p, x_t.unsafe_ptr().as_imm(), whole_p.as_imm().unsafe_bitcast[Int32](), rows, False, ctx)
            send[True]()
