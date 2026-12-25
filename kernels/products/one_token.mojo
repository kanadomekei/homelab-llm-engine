"""Matrix products for one token on the GPU, as parts of a kernel: each block makes some output columns.

- `_gemv_floats`: the input stays in floats.
- `_gemv_whole`: in 8-bit whole numbers. `_round` prepares the input, also that of `_product_tile` in many_tokens.mojo.

Which one a form of weights takes, weights.mojo says (FLOATS).

The product follows `max/kernels/src/linalg/grouped_gemv.mojo` in modular/modular, Copyright (c) 2026, Modular Inc.,
licensed under the Apache License v2.0 with LLVM Exceptions. This file is under the same license; see LICENSE.
"""

import max.gpu.primitives.warp as warp
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.sync import barrier
from std.memory import bitcast
from std.sys import inlined_assembly
from std.utils import StaticTuple

from ..experts.state import MISSES
from .numbers import SILU, _rounded, _swiglu, _write_rounded
from .weights import Group, Scales, Weights

comptime MOE_THREADS = 128
comptime MOE_TILE = 32  # output columns per block
comptime MOE_COLUMNS = MOE_TILE // (MOE_THREADS // 32)  # output columns per warp
comptime MOE_MAX_FFN = 2048  # most values between an expert's two matrices, where floats are multiplied


@always_inline
def _gemv_floats[
    dtype: DType, //, Form: Weights, SWIGLU: Bool, ACT: Int = SILU, SHUFFLED: Int = 0
](
    dst: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    src: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    matrix: ImmPointer[UInt8, ImmUntrackedOrigin],
    scales: Scales,
    start: Int,
    rows: Int,
    tile: Int,
    n: Int,
    k: Int,
    ready: MutPointer[Float32, MutUntrackedOrigin, address_space=.shared],
    order: ImmPointer[UInt32, ImmUntrackedOrigin],
):
    """Computes MOE_TILE output columns of `matrix` ([n, k]) times the `rows` tokens from `start`, one after the other.

    Each warp (32 threads) makes MOE_COLUMNS columns alone. Were all 128 threads to share one column, most would idle:
    a column of 704 4-bit weights is only 22 reads of 16 bytes.
    With SWIGLU, a source row holds two halves of `k` values, and the input is silu(first) * second, or what ACT says.
    The block computes that input once, into `ready` (MOE_MAX_FFN values), for its four warps.
    With SHUFFLED, row i of the result belongs to row `order[i] / SHUFFLED` of `src`. Otherwise `order` is not read.
    """
    comptime assert Form.FLOATS and not Form.LESS and not Form.BIASED
    comptime VEC = 128 // Form.BITS  # weights in 16 bytes
    var tid = Int(thread_idx.x)
    var lane = tid % 32
    var n0 = tile * MOE_TILE + tid // 32 * MOE_COLUMNS
    for at in range(start, start + rows):
        var acc = SIMD[DType.float32, MOE_COLUMNS](0)
        comptime if SWIGLU:
            barrier()  # the row before is done with `ready`
            var row = src.unsafe_offset(at * 2 * k)
            for i0 in range(tid * 8, k, MOE_THREADS * 8):
                var x = row.unsafe_offset(i0).unsafe_load[width=8, alignment=16]().cast[DType.float32]()
                var up = row.unsafe_offset(k + i0).unsafe_load[width=8, alignment=16]().cast[DType.float32]()
                x = _swiglu[ACT](x, up)
                comptime for i in range(8):
                    ready[unsafe_offset=i0 + i] = x[i]
            barrier()
        var row = src.unsafe_offset((Int(order[unsafe_offset=at]) // SHUFFLED if SHUFFLED > 0 else at) * k)
        for k0 in range(lane * VEC, k, 32 * VEC):
            var x = SIMD[DType.float32, VEC](0)
            comptime if SWIGLU:
                comptime for i in range(VEC):
                    x[i] = ready[unsafe_offset=k0 + i]
            else:
                x = row.unsafe_offset(k0).unsafe_load[width=VEC, alignment=16]().cast[DType.float32]()
            var sum = Float32(0)
            comptime if Form.BITS == 4:
                comptime for i in range(VEC):
                    sum += x[i]
            comptime for j in range(MOE_COLUMNS):
                var part = Float32(0)
                var weights = matrix.unsafe_offset(((n0 + j) * k + k0) * Form.BITS // 8)
                comptime if Form.BITS == 4:
                    # A 4-bit w placed in a float's highest fraction bits makes 1 + w / 16 without a conversion. So
                    # sum(x * (w - 8)) = 16 * (sum(x * float) - 1.5 * sum(x)).
                    comptime assert Form.PLUS == 8
                    var words = weights.unsafe_bitcast[UInt32]().unsafe_load[width=4, alignment=16]()
                    comptime for i in range(VEC):
                        comptime at = 8 * (i % 4) + (4 if i >= 16 else 0)
                        var bits = words[i % 16 // 4]
                        comptime if at <= 19:
                            bits = bits << UInt32(19 - at)
                        else:
                            bits = bits >> UInt32(at - 19)
                        part = x[i].fma(bitcast[DType.float32]((bits & 0x780000) | 0x3F800000), part)
                    part = 16 * part - 24 * sum
                else:
                    var w = weights.unsafe_bitcast[Int8]().unsafe_load[width=VEC, alignment=16]().cast[DType.float32]()
                    comptime for i in range(VEC):
                        part = x[i].fma(w[i], part)
                acc[j] += part * Form.scale(scales, k // 32, n0 + j, k0 // 32)[0]
        comptime for j in range(MOE_COLUMNS):
            var total = warp.sum(acc[j])
            if lane == 0:
                dst[unsafe_offset=at * n + n0 + j] = total.cast[dtype]()


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MOE_THREADS)))
@__name(t"product_round_{SWIGLU}")
def _round_kernel[
    dtype: DType, SWIGLU: Bool, ACT: Int
](
    dst: MutPointer[UInt8, MutUntrackedOrigin],
    src: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    state: ImmPointer[Int32, ImmUntrackedOrigin],
    rows: Int32,
    k_arg: Int32,
    stride: Int32,
    again: Int32,
):
    """Rounds the rows of `src` to 8-bit whole numbers for `_gemv_whole`. With SWIGLU it first computes the second matrix's input.

    Each thread takes 32 values. `again`: the call after the new experts, with nothing to do if there were none.
    """
    if again == 1 and state[unsafe_offset=MISSES] == 0:
        return
    var k = Int(k_arg)
    var i = Int(block_idx.x) * MOE_THREADS + Int(thread_idx.x)
    var row = i // (k // 32)
    var part = i % (k // 32)
    if row >= Int(rows):
        return
    var x = SIMD[DType.float32, 32](0)
    comptime for j in range(4):
        var at = src.unsafe_offset(row * (2 * k if SWIGLU else k) + part * 32 + j * 8)
        var a = at.unsafe_load[width=8, alignment=16]().cast[DType.float32]()
        comptime if SWIGLU:
            a = _swiglu[ACT](a, at.unsafe_offset(k).unsafe_load[width=8, alignment=16]().cast[DType.float32]())
        x = x.insert[offset=8 * j](a)
    _write_rounded(dst.unsafe_offset(row * Int(stride)), k, part, x)


@always_inline
def _dot4(a: UInt32, b: UInt32, sum: Int32) -> Int32:
    """Multiplies four pairs of 8-bit whole numbers and adds them to `sum`, in one instruction."""
    return inlined_assembly["dp4a.s32.s32 $0, $1, $2, $3;", Int32, constraints="=r,r,r,r", has_side_effect=False](a, b, sum)


@always_inline
def _gemv_whole[
    dtype: DType, //, Form: Weights, SHUFFLED: Int = 0
](
    dst: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    src: ImmPointer[UInt8, ImmUntrackedOrigin],
    stride: Int,
    matrix: ImmPointer[UInt8, ImmUntrackedOrigin],
    start: Int,
    rows: Int,
    tile: Int,
    n: Int,
    k: Int,
    bias: ImmPointer[Float32, ImmUntrackedOrigin],
    order: ImmPointer[UInt32, ImmUntrackedOrigin],
):
    """`_gemv_floats` for the 4-bit forms without FLOATS, in whole numbers. `src` comes from `_round_kernel`, `stride` bytes a row.

    One instruction multiplies four pairs, where floats take one for each.
    `bias` holds a number to add to each output column, if Form is BIASED. It is not read otherwise.
    """
    comptime assert Form.BITS == 4
    comptime assert MOE_COLUMNS == 8, "one thread of eight ends with each result"
    var tid = Int(thread_idx.x)
    var lane = tid % 32
    var n0 = tile * MOE_TILE + tid // 32 * MOE_COLUMNS
    var scales = matrix.unsafe_offset(n * k // 2).unsafe_bitcast[Float16]()
    for at in range(start, start + rows):
        var row = src.unsafe_offset((Int(order[unsafe_offset=at]) // SHUFFLED if SHUFFLED > 0 else at) * stride)
        var acc = SIMD[DType.float32, MOE_COLUMNS](0)
        for part in range(lane, k // 32, 32):
            var x = SIMD[DType.uint32, 8](0)
            comptime for half in range(2):
                var some = row.unsafe_offset(part * 32 + 16 * half).unsafe_bitcast[UInt32]().unsafe_load[width=4, alignment=16]()
                comptime for i in range(4):
                    x[4 * half + i] = some[i]
            var two = row.unsafe_offset(k + part * 8).unsafe_bitcast[UInt32]().unsafe_load[width=2, alignment=8]()
            var scale = bitcast[DType.float32](two[0])
            var sum = bitcast[DType.int32](two[1])
            comptime for j in range(MOE_COLUMNS):
                var words = matrix.unsafe_offset((n0 + j) * k // 2 + part * 16).unsafe_bitcast[UInt32]().unsafe_load[width=4, alignment=16]()
                var dot = Int32(0)
                var codes = Group(0)
                comptime for i in range(4):
                    codes[i] = words[i]
                var w = Form.stored(codes)
                comptime for i in range(8):
                    dot = _dot4(x[i], w[i], dot)
                var two = Form.scale(scales, k // 32, n0 + j, part)
                comptime if Form.LESS:
                    comptime assert Form.PLUS == 0
                    acc[j] = scale.fma(Float32(dot) * two[0] - Float32(sum) / 8 * two[1], acc[j])
                else:
                    acc[j] = Float32(dot - Int32(Form.PLUS // 8) * sum).fma(scale * two[0], acc[j])
        # Adds up the 32 threads' parts of the results. Pairs of threads swap halves, so each step leaves half as many; at last each has one.
        comptime for step in range(3):
            comptime HALF = MOE_COLUMNS >> (step + 1)
            var upper = lane & HALF != 0
            comptime for i in range(HALF):
                var keep = acc[i + HALF] if upper else acc[i]
                var give = acc[i] if upper else acc[i + HALF]
                acc[i] = keep + warp.shuffle_xor(give, UInt32(HALF))
        acc[0] += warp.shuffle_xor(acc[0], UInt32(8))  # four groups of 8 threads still have parts of the same results
        acc[0] += warp.shuffle_xor(acc[0], UInt32(16))
        if lane < MOE_COLUMNS:
            comptime if Form.BIASED:
                acc[0] += bias[unsafe_offset=n0 + lane]
            dst[unsafe_offset=at * n + n0 + lane] = acc[0].cast[dtype]()


def _round[
    dtype: DType, //, SWIGLU: Bool, ACT: Int
](
    dst: MutPointer[UInt8, _],
    src: ImmPointer[Scalar[dtype], _],
    state_row: ImmPointer[Int32, _],
    rows: Int,
    k: Int,
    stride: Int,
    again: Int,
    ctx: DeviceContext,
) raises:
    ctx.enqueue_function[_round_kernel[dtype, SWIGLU, ACT]](
        dst.unsafe_origin_cast[MutUntrackedOrigin](),
        src.unsafe_origin_cast[ImmUntrackedOrigin](),
        state_row.unsafe_origin_cast[ImmUntrackedOrigin](),
        Int32(rows), Int32(k), Int32(stride), Int32(again),
        grid_dim=(rows * (k // 32) + MOE_THREADS - 1) // MOE_THREADS, block_dim=MOE_THREADS)
