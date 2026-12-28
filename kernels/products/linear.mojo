"""`product.linear`: an ordinary product with a packed matrix (weights.mojo), for the parts that are not experts."""

import extensibility
from extensibility import Input, Output, Tensor
from extensibility.workspace import Workspace
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx
from max.gpu.host import DeviceContext
from std.memory import unsafe_stack_allocation
from std.utils import StaticTuple

from ..pointers import as_imm, imm_ptr, mut_ptr, size, ws_mut
from ..device import TILE, TILE_ROWS, TILE_THREADS, _product_tile
from .numbers import _rounded
from .one_token import MOE_THREADS, MOE_TILE, _gemv_floats, _gemv_whole, _round
from .weights import FormOf, NOTHING, Weights, _packed, known_form


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(TILE_THREADS if MANY else MOE_THREADS)))
@__name(t"product_linear_{MANY}")
def _linear_kernel[
    dtype: DType, Form: Weights, MANY: Bool, N: Int, K: Int
](
    y: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    x: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    whole: ImmPointer[UInt8, ImmUntrackedOrigin],
    weights: ImmPointer[UInt8, ImmUntrackedOrigin],
    rows: Int32,
):
    var scales = weights.unsafe_offset(N * K * Form.BITS // 8).unsafe_bitcast[Float16]()
    var no_bias = scales.unsafe_bitcast[Float32]()
    var no_order = scales.unsafe_bitcast[UInt32]()
    comptime if MANY:
        var tiles = N // TILE
        var start = Int(block_idx.x) // tiles * TILE_ROWS
        _product_tile[Form](y, whole, _rounded(K), weights, scales, start, min(Int(rows) - start, TILE_ROWS), Int(block_idx.x) % tiles, N, K, no_bias, no_order)
    elif not Form.FLOATS:
        _gemv_whole[Form](y, whole, _rounded(K), weights, 0, 1, Int(block_idx.x), N, K, no_bias, no_order)
    else:
        var unused = unsafe_stack_allocation[1, Float32, address_space=.shared]()
        _gemv_floats[Form, False](y, x, weights, scales, 0, 1, Int(block_idx.x), N, K, unused.unsafe_origin_cast[MutUntrackedOrigin](), no_order)


@extensibility.register("product.linear")
struct ProductLinear:
    """An ordinary product by the experts' method: `x` [tokens, K], `weights` [N, bytes]: packed in the given FORM, scales included.

    `whole` is working space: K * 5 / 4 bytes a token.
    N and K are known when the graph is made, so each matrix gets a kernel for its size, which is faster.
    """

    @staticmethod
    def workspace_size[FORM: StaticString, N: Int, K: Int](x: Some[Tensor], weights: Some[Tensor]) -> Int:
        return size[0](x) * _rounded(K)

    @staticmethod
    def execute[FORM: StaticString, N: Int, K: Int](
        y: Some[Output & Tensor],
        x: Some[Input & Tensor],
        weights: Some[Input & Tensor],
        ws: Some[Workspace],
        ctx: DeviceContext,
    ) raises:
        comptime D = type_of(x).dtype
        comptime assert known_form(FORM), "there is no such form of weights"
        comptime Form: Weights = FormOf[FORM]
        comptime assert Form.BESIDE == NOTHING, "product.linear: this form needs more than the matrix"
        comptime assert N % TILE == 0 and K % Form.BLOCK == 0, "product.linear: this size of matrix does not work"
        var rows = size[0](x)
        if size[1](x) != K or size[0](weights) != N or size[1](weights) != _packed(K, Form.BITS):
            raise Error("product.linear: shapes do not fit")
        var whole_p = ws_mut[.uint8](ws, rows * _rounded(K))

        def send[MANY: Bool]() raises {imm}:
            ctx.enqueue_function[_linear_kernel[D, Form, MANY, N, K]](
                mut_ptr[D](y),
                imm_ptr[D](x),
                whole_p.as_imm(),
                imm_ptr[.uint8](weights),
                Int32(rows),
                grid_dim=N // TILE * ((rows + TILE_ROWS - 1) // TILE_ROWS) if MANY else N // MOE_TILE, block_dim=TILE_THREADS if MANY else MOE_THREADS)

        if rows > 1 or not Form.FLOATS:
            _round[False, "silu", K](whole_p, imm_ptr[D](x), whole_p.as_imm().unsafe_bitcast[Int32](), rows, False, ctx)
        if rows == 1:
            send[False]()
        else:
            send[True]()
