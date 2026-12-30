"""`product.dense`: an ordinary MLP with a gate, with packed weights (matrix.mojo). An expert that every token uses and that never leaves VRAM."""

import extensibility
from extensibility import Input, Output, Tensor
from extensibility.workspace import Workspace
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.sys import size_of
from std.utils import StaticTuple

from shared.forms import FormOf, NOTHING, Weights, _packed, known_form
from ..pointers import as_imm, imm_ptr, mut_ptr, side_by_side, size, ws_mut
from .linear import _linear_kernel
from ..device import TILE, TILE_ROWS, TILE_THREADS, _product_tile
from .matrix import Matrix, Rows
from .numbers import Activation, ActivationOf, _rounded, known_activation
from .one_token import MOE_THREADS, MOE_TILE, _round


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(TILE_THREADS)))
@__name("product_dense_up")
def _up_kernel[
    dtype: DType, Form: Weights, Act: Activation, N: Int, K: Int
](
    whole_h: MutPointer[UInt8, MutUntrackedOrigin],
    whole_x: ImmPointer[UInt8, ImmUntrackedOrigin],
    weights: ImmPointer[UInt8, ImmUntrackedOrigin],
    rows: Int32,
):
    """Many tokens' first product and gate, straight to the 8-bit input of the second."""
    var tiles = N // TILE
    var start = Int(block_idx.x) // tiles * TILE_ROWS
    _product_tile[GATED=True, Act=Act](whole_h.unsafe_bitcast[Scalar[dtype]](), whole_x, Matrix[Form, N, K](weights), Rows(start, min(Int(rows) - start, TILE_ROWS)), Int(block_idx.x) % tiles)


@__name("product_dense_gate")
def _gate_kernel[dtype: DType, Act: Activation](h: MutPointer[Scalar[dtype], MutUntrackedOrigin], k: Int32):
    """One token's gate: the second half of `h` joined to the first by Act, in the first's place."""
    var i = 8 * (Int(block_idx.x) * MOE_THREADS + Int(thread_idx.x))
    if i < Int(k):
        var gate = h.unsafe_offset(i).unsafe_load[width=8, alignment=16]().cast[DType.float32]()
        var up = h.unsafe_offset(Int(k) + i).unsafe_load[width=8, alignment=16]().cast[DType.float32]()
        h.unsafe_offset(i).unsafe_store[width=8, alignment=16](0, Act.joined(gate, up).cast[dtype]())


def _pieces[dtype: DType](rows: Int, dim: Int, ffn: Int) -> Tuple[Int, Int, Int]:
    """The working space: `h`, `whole_x` and `whole_h`."""
    return side_by_side(2 * ffn * size_of[Scalar[dtype]](), rows * _rounded(dim), rows * _rounded(ffn))


@extensibility.register("product.dense")
struct ProductDense:
    """`x` [tokens, dim]; `up` is the gate's matrix above the other one, [2 * FFN, DIM], and `down` [DIM, FFN], both packed (shared/forms/).

    `h` [1, 2 * FFN], `whole_x` and `whole_h` (5 / 4 bytes a number, for each token) are working space.
    """

    @staticmethod
    def workspace_size[ACT: StaticString, FORM: StaticString, DIM: Int, FFN: Int](
        x: Some[Tensor],
        up: Some[Tensor],
        down: Some[Tensor],
    ) -> Int:
        return _pieces[type_of(x).dtype](size[0](x), DIM, FFN)[2]

    @staticmethod
    def execute[ACT: StaticString, FORM: StaticString, DIM: Int, FFN: Int](
        y: Some[Output & Tensor],
        x: Some[Input & Tensor],
        up: Some[Input & Tensor],
        down: Some[Input & Tensor],
        ws: Some[Workspace],
        ctx: DeviceContext,
    ) raises:
        comptime D = type_of(x).dtype
        comptime assert known_form(FORM), "there is no such form of weights"
        comptime Form: Weights = FormOf[FORM]
        comptime assert known_activation(ACT), "there is no such activation"
        comptime Act: Activation = ActivationOf[ACT]
        comptime assert Form.FLOATS and Form.BESIDE == NOTHING, "product.dense: only for q4_0 and q8_0"
        var rows = size[0](x)
        comptime assert DIM % TILE == 0 and FFN % TILE == 0, "product.dense: these sizes do not work"
        var fits = size[1](x) == DIM and size[0](up) == 2 * FFN and size[1](up) == _packed(DIM, Form.BITS) and size[0](down) == DIM and size[1](down) == _packed(FFN, Form.BITS)
        if not fits:
            raise Error("product.dense: shapes do not fit")
        var off_wx, off_wh, total = _pieces[D](rows, DIM, FFN)
        var y_p = mut_ptr[D](y)
        var h_p = ws_mut[D](ws, total, 0)
        var whole_x_p = ws_mut[.uint8](ws, total, off_wx)
        var whole_h_p = ws_mut[.uint8](ws, total, off_wh)
        var x_p = imm_ptr[D](x)
        var up_p = imm_ptr[.uint8](up)
        var down_p = imm_ptr[.uint8](down)

        if rows == 1:
            ctx.enqueue_function[_linear_kernel[D, Form, False, 2 * FFN, DIM]](
                h_p, x_p, whole_x_p.as_imm(), up_p, Int32(1), grid_dim=2 * FFN // MOE_TILE, block_dim=MOE_THREADS)
            ctx.enqueue_function[_gate_kernel[D, Act]](h_p, Int32(FFN), grid_dim=(FFN // 8 + MOE_THREADS - 1) // MOE_THREADS, block_dim=MOE_THREADS)
            ctx.enqueue_function[_linear_kernel[D, Form, False, DIM, FFN]](
                y_p, h_p.as_imm(), whole_h_p.as_imm(), down_p, Int32(1), grid_dim=DIM // MOE_TILE, block_dim=MOE_THREADS)
            return
        _round[DIM](whole_x_p, x_p, up_p.unsafe_bitcast[Int32](), rows, False, ctx)
        var blocks = (rows + TILE_ROWS - 1) // TILE_ROWS
        ctx.enqueue_function[_up_kernel[D, Form, Act, 2 * FFN, DIM]](
            whole_h_p, whole_x_p.as_imm(), up_p, Int32(rows), grid_dim=blocks * (2 * FFN // TILE), block_dim=TILE_THREADS)
        ctx.enqueue_function[_linear_kernel[D, Form, True, DIM, FFN]](
            y_p, x_p, whole_h_p.as_imm(), down_p, Int32(rows), grid_dim=blocks * (DIM // TILE), block_dim=TILE_THREADS)
