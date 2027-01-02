"""`mixer.up_mix`: fuses Qwen4's Mixer epilogue (silu(down / rows) -> up projection -> sigmoid -> weighted mean over rows).

Eliminates both the intermediate `[tokens, rows * dim]` up-projection buffer and the separate silu/mixture launches (162 fewer
kernel launches per token in Qwen4).
"""

import extensibility
import max.gpu.primitives.warp as warp
from extensibility import Input, Output, Tensor
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.math import exp
from std.utils import StaticTuple

from shared.forms import _packed
from ..pointers import as_imm, as_mut, imm_ptr, mut_ptr, size

comptime MIXER_THREADS = 128  # 4 warps per block, 1 warp per output column


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MIXER_THREADS)))
@__name(t"mixer_up_mix_{ROWS}")
def _up_mix_kernel[
    ROWS: Int
](
    y: MutPointer[Float32, MutUntrackedOrigin],
    normed: ImmPointer[Float32, ImmUntrackedOrigin],
    down: ImmPointer[Float32, ImmUntrackedOrigin],
    up: ImmPointer[UInt8, ImmUntrackedOrigin],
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
    var weight = up.unsafe_bitcast[Int8]()
    var scale = up.unsafe_offset(ROWS * Int(dim) * k).unsafe_bitcast[Float16]()  # after all weights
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


def _up_mix[
    ROWS: Int
](
    y: MutPointer[Float32, _],
    normed: ImmPointer[Float32, _],
    down: ImmPointer[Float32, _],
    up: ImmPointer[UInt8, _],
    tokens: Int,
    dim: Int,
    rank: Int,
    ctx: DeviceContext,
) raises:
    """Starts the kernel: for the operation, and for tests/engine/test_kernels.mojo."""
    comptime WARPS = MIXER_THREADS // 32
    ctx.enqueue_function[_up_mix_kernel[ROWS]](
        as_mut(y),
        as_imm(normed),
        as_imm(down),
        as_imm(up),
        Int32(tokens),
        Int32(dim),
        Int32(rank),
        grid_dim=(tokens * dim + WARPS - 1) // WARPS,
        block_dim=MIXER_THREADS,
    )


@extensibility.register("mixer.up_mix")
struct MixerUpMix:
    """Fused Mixer epilogue: `normed` [tokens, rows * dim], `down` [tokens, rank], `up` [rows * dim, bytes]: a packed matrix in Q8_0, for `rank` numbers."""

    @staticmethod
    def execute[ROWS: Int](
        y: Some[Output & Tensor],
        normed: Some[Input & Tensor],
        down: Some[Input & Tensor],
        up: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        var tokens = size[0](normed)
        var dim = size[1](y)
        var rank = size[1](down)
        var fits = size[1](normed) == ROWS * dim and size[0](up) == ROWS * dim
        fits = fits and size[1](up) == _packed(rank, 8) and rank % 256 == 0
        if not fits:
            raise Error("mixer.up_mix: shapes do not fit")
        _up_mix[ROWS](mut_ptr[.float32](y), imm_ptr[.float32](normed), imm_ptr[.float32](down), imm_ptr[.uint8](up), tokens, dim, rank, ctx)
