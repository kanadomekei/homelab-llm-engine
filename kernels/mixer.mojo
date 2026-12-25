"""`mixer.up_mix`: fuses Qwen4's Mixer epilogue (silu(down / rows) -> up projection -> sigmoid -> weighted mean over rows).

Eliminates both the intermediate `[tokens, rows * dim]` up-projection buffer and the separate silu/mixture launches (162 fewer
kernel launches per token in Qwen4).
"""

import extensibility
import max.gpu.primitives.warp as warp
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.math import exp
from std.utils import StaticTuple

comptime MIXER_THREADS = 128  # 4 warps per block, 1 warp per output column


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MIXER_THREADS)))
@__name(t"mixer_up_mix_{ROWS}")
def _up_mix_kernel[
    ROWS: Int
](
    y: MutPointer[Float32, MutUntrackedOrigin],
    normed: ImmPointer[Float32, ImmUntrackedOrigin],
    down: ImmPointer[Float32, ImmUntrackedOrigin],
    weight: ImmPointer[Int8, ImmUntrackedOrigin],
    scale: ImmPointer[Float16, ImmUntrackedOrigin],
    tokens: Int32,
    dim: Int32,
    rank: Int32,
):
    """Each warp computes one output column `d` for one token `t` across all `ROWS` residual branches."""
    var work = Int(block_idx.x) * (MIXER_THREADS // 32) + Int(thread_idx.x) // 32
    var lane = Int(thread_idx.x) % 32
    var d = work % Int(dim)
    var t = work // Int(dim)
    if t >= Int(tokens):
        return
    var k = Int(rank)
    var groups = k // 32
    var down_row = down.unsafe_offset(t * k)
    var inv_rows = Float32(1) / Float32(ROWS)
    var acc = Float32(0)
    comptime for r in range(ROWS):
        var row_idx = r * Int(dim) + d
        var w_row = weight.unsafe_offset(row_idx * k)
        var s_row = scale.unsafe_offset(row_idx * groups)
        var part = Float32(0)
        for k0 in range(lane * 8, k, 256):
            var raw = down_row.unsafe_offset(k0).unsafe_load[width=8, alignment=16]() * inv_rows
            var gx = raw / (Float32(1) + exp(-raw))
            var w = w_row.unsafe_offset(k0).unsafe_load[width=8, alignment=8]().cast[DType.float32]()
            var sc = s_row[unsafe_offset=k0 // 32].cast[DType.float32]()
            part += (gx * w).reduce_add() * sc
        var u = warp.sum(part)
        if lane == 0:
            var gate = Float32(1) / (Float32(1) + exp(-u))
            acc += normed[unsafe_offset=t * ROWS * Int(dim) + row_idx] * gate
    if lane == 0:
        y[unsafe_offset=t * Int(dim) + d] = acc * inv_rows


@extensibility.register("mixer.up_mix")
struct MixerUpMix:
    """Fused Mixer epilogue: `normed` [tokens, rows * dim], `down` [tokens, rank], 8-bit `weight` [rows * dim, rank], `scale` [rows * dim, rank / 32]."""

    @staticmethod
    def execute[ROWS: Int](
        y: Some[Output & Tensor],
        normed: Some[Input & Tensor],
        down: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        scale: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(normed), TileTensorable)
        comptime assert conforms_to(type_of(down), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(scale), TileTensorable)
        var out_t = y.to_tile_tensor[.float32]()
        var normed_t = normed.to_tile_tensor[.float32]()
        var down_t = down.to_tile_tensor[.float32]()
        var w_t = weight.to_tile_tensor[.int8]()
        var s_t = scale.to_tile_tensor[.float16]()
        var tokens = Int(normed_t.dim[0]())
        var dim = Int(out_t.dim[1]())
        var rank = Int(down_t.dim[1]())
        var fits = Int(normed_t.dim[1]()) == ROWS * dim and Int(w_t.dim[0]()) == ROWS * dim and Int(w_t.dim[1]()) == rank
        fits = fits and Int(s_t.dim[0]()) == ROWS * dim and Int(s_t.dim[1]()) == rank // 32 and rank % 256 == 0
        if not fits:
            raise Error("mixer.up_mix: shapes do not fit")
        var warps = MIXER_THREADS // 32
        ctx.enqueue_function[_up_mix_kernel[ROWS]](
            out_t.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            normed_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            down_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            w_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            s_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            Int32(tokens),
            Int32(dim),
            Int32(rank),
            grid_dim=(tokens * dim + warps - 1) // warps,
            block_dim=MIXER_THREADS,
        )
