"""`product.dense`: an ordinary MLP with a gate, in 4 bits. An expert that every token uses and that never leaves VRAM."""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.utils import StaticTuple

from .linear import _linear_kernel
from .many_tokens import TILE, TILE_ROWS, TILE_THREADS, _product_tile
from .numbers import SILU, _rounded, _swiglu
from .one_token import MOE_THREADS, MOE_TILE, _round
from .weights import Signed4, _packed


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(TILE_THREADS)))
@__name("product_dense_up")
def _up_kernel[
    dtype: DType, ACT: Int
](
    whole_h: MutPointer[UInt8, MutUntrackedOrigin],
    whole_x: ImmPointer[UInt8, ImmUntrackedOrigin],
    weights: ImmPointer[UInt8, ImmUntrackedOrigin],
    rows: Int32,
    n: Int32,
    k: Int32,
):
    """Many tokens' first product and gate, straight to the 8-bit input of the second."""
    var by = weights.unsafe_offset(Int(n) * Int(k) // 2).unsafe_bitcast[Float16]()
    var tiles = Int(n) // TILE
    var start = Int(block_idx.x) // tiles * TILE_ROWS
    _product_tile[Signed4, GATED=True, ACT=ACT](whole_h.unsafe_bitcast[Scalar[dtype]](), whole_x, _rounded(Int(k)), weights, by, start, min(Int(rows) - start, TILE_ROWS), Int(block_idx.x) % tiles, Int(n), Int(k), by.unsafe_bitcast[Float32](), by.unsafe_bitcast[UInt32]())


@__name("product_dense_gate")
def _gate_kernel[dtype: DType, ACT: Int](h: MutPointer[Scalar[dtype], MutUntrackedOrigin], k: Int32):
    """One token's gate: the second half of `h` times ACT of the first, in the first's place."""
    var i = 8 * (Int(block_idx.x) * MOE_THREADS + Int(thread_idx.x))
    if i < Int(k):
        var gate = h.unsafe_offset(i).unsafe_load[width=8, alignment=16]().cast[DType.float32]()
        var up = h.unsafe_offset(Int(k) + i).unsafe_load[width=8, alignment=16]().cast[DType.float32]()
        h.unsafe_offset(i).unsafe_store[width=8, alignment=16](0, _swiglu[ACT](gate, up).cast[dtype]())


@extensibility.register("product.dense")
struct ExpertCacheDense:
    """`x` [tokens, dim]; `up` is the gate's matrix above the other one, [2 * ffn, dim], and `down` [dim, ffn], both packed (models/shared/gguf.py).

    `h` [1, 2 * ffn], `whole_x` and `whole_h` (5 / 4 bytes a number, for each token) are working space.
    """

    @staticmethod
    def execute[ACT: Int](
        y: Some[Output & Tensor],
        h: Some[Output & Tensor],
        whole_x: Some[Output & Tensor],
        whole_h: Some[Output & Tensor],
        x: Some[Input & Tensor],
        up: Some[Input & Tensor],
        down: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(h), TileTensorable)
        comptime assert conforms_to(type_of(whole_x), TileTensorable)
        comptime assert conforms_to(type_of(whole_h), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(up), TileTensorable)
        comptime assert conforms_to(type_of(down), TileTensorable)
        comptime D = type_of(x).dtype
        var x_t = x.to_tile_tensor[D]()
        var up_t = up.to_tile_tensor[.uint8]()
        var down_t = down.to_tile_tensor[.uint8]()
        var whole_x_t = whole_x.to_tile_tensor[.uint8]()
        var whole_h_t = whole_h.to_tile_tensor[.uint8]()
        var rows = Int(x_t.dim[0]())
        var dim = Int(x_t.dim[1]())
        var ffn = Int(up_t.dim[0]()) // 2
        var fits = dim % TILE == 0 and ffn % TILE == 0 and Int(up_t.dim[1]()) == _packed(dim) and Int(down_t.dim[0]()) == dim and Int(down_t.dim[1]()) == _packed(ffn)
        fits = fits and Int(whole_x_t.dim[1]()) == _rounded(dim) and Int(whole_h_t.dim[1]()) == _rounded(ffn) and Int(h.to_tile_tensor[D]().dim[1]()) == 2 * ffn
        if not fits:
            raise Error("product.dense: shapes do not fit")
        var y_p = y.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var h_p = h.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var x_p = x_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
        var up_p = up_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
        var down_p = down_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
        var whole_x_p = whole_x_t.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var whole_h_p = whole_h_t.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var up_scales = up_p.unsafe_offset(ffn * dim).unsafe_bitcast[Float16]()
        var down_scales = down_p.unsafe_offset(dim * ffn // 2).unsafe_bitcast[Float16]()

        if rows == 1:
            ctx.enqueue_function[_linear_kernel[D, Signed4, False]](
                h_p, x_p, whole_x_p.as_imm(), up_p, up_scales, Int32(1), Int32(2 * ffn), Int32(dim), grid_dim=2 * ffn // MOE_TILE, block_dim=MOE_THREADS)
            ctx.enqueue_function[_gate_kernel[D, ACT]](h_p, Int32(ffn), grid_dim=(ffn // 8 + MOE_THREADS - 1) // MOE_THREADS, block_dim=MOE_THREADS)
            ctx.enqueue_function[_linear_kernel[D, Signed4, False]](
                y_p, h_p.as_imm(), whole_h_p.as_imm(), down_p, down_scales, Int32(1), Int32(dim), Int32(ffn), grid_dim=dim // MOE_TILE, block_dim=MOE_THREADS)
            return
        _round[False, SILU](whole_x_p, x_p, up_p.unsafe_bitcast[Int32](), rows, dim, _rounded(dim), 0, ctx)
        var blocks = (rows + TILE_ROWS - 1) // TILE_ROWS
        ctx.enqueue_function[_up_kernel[D, ACT]](
            whole_h_p, whole_x_p.as_imm(), up_p, Int32(rows), Int32(2 * ffn), Int32(dim), grid_dim=blocks * (2 * ffn // TILE), block_dim=TILE_THREADS)
        ctx.enqueue_function[_linear_kernel[D, Signed4, True]](
            y_p, x_p, whole_h_p.as_imm(), down_p, down_scales, Int32(rows), Int32(dim), Int32(ffn), grid_dim=blocks * (dim // TILE), block_dim=TILE_THREADS)
