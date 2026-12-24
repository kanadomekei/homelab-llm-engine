"""Matrix products with bfloat16, 8-bit or 4-bit weights, as parts of a kernel: each block makes some output columns.

- `_gemv_block`: in floats. For one token, and for weights that are not in 4 bits.
- `_gemv_whole`: in 8-bit whole numbers, for many tokens and 4-bit weights. `_round` prepares its input.

4-bit weights are laid out as in engine/gguf.py's `pack`, from GGUF's Q4_0: a matrix is [n, k / 2] bytes, the first 16 of
32 weights in the low halves, then [n, k / 32] float16 scales. The dtype is uint8.
MXFP4 weights (`MX`) are 4-bit floats: a sign and one of 0, 1, 2, 3, 4, 6, 8, 12. They are laid out by `pack_mx`: the same, but
with the weights in order, two in each byte.

The product follows `max/kernels/src/linalg/grouped_gemv.mojo` in modular/modular, Copyright (c) 2026, Modular Inc.,
licensed under the Apache License v2.0 with LLVM Exceptions. This file is under the same license; see LICENSE.
"""

import max.gpu.primitives.warp as warp
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.sync import barrier
from std.math import exp, round
from std.memory import bitcast
from std.sys import inlined_assembly
from std.sys.info import size_of
from std.utils import StaticTuple

from .state import MISSES

comptime MOE_THREADS = 128
comptime MOE_TILE = 32  # output columns per block
comptime SHARED_ROWS = 4  # tokens that share each weight they read. One token alone gets kernels of its own, which need fewer registers
comptime MOE_COLUMNS = MOE_TILE // (MOE_THREADS // 32)  # output columns per warp
comptime MOE_MAX_FFN = 1024  # most values between an expert's two matrices, where floats are multiplied

# An expert multiplies its two halves after one of these.
comptime SILU = 0
comptime GELU = 1  # the tanh form
comptime CLAMPED = 2  # gpt-oss: a sharper silu, both halves held within 7, and 1 added to the second


@always_inline
def _matrix_bytes[W: DType](weights: Int) -> Int:
    """4-bit weights take 18 bytes for every 32."""
    return weights // 16 * 9 if W == DType.uint8 else weights * size_of[Scalar[W]]()


@always_inline
def _swiglu[ACT: Int](x: SIMD[DType.float32, 8], up: SIMD[DType.float32, 8]) -> SIMD[DType.float32, 8]:
    comptime if ACT == CLAMPED:
        var a = min(x, 7)
        return a / (1 + exp(-1.702 * a)) * (min(max(up, -7), 7) + 1)
    comptime if ACT == GELU:  # tanh(a) = 1 - 2 / (exp(2a) + 1)
        return x * (1 - 1 / (exp(1.5957691216057308 * (x + 0.044715 * x * x * x)) + 1)) * up
    return x / (1 + exp(-x)) * up


@always_inline
def _gemv_block[
    dtype: DType, W: DType, S: DType, //, ROWS: Int, SWIGLU: Bool, ACT: Int = SILU
](
    dst: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    src: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    matrix: ImmPointer[Scalar[W], ImmUntrackedOrigin],
    scales: ImmPointer[Scalar[S], ImmUntrackedOrigin],
    start: Int,
    rows: Int,
    tile: Int,
    n: Int,
    k: Int,
    ready: MutPointer[Float32, MutUntrackedOrigin, address_space=.shared],
):
    """Computes MOE_TILE output columns of `matrix` ([n, k]) times the `rows` tokens from `start`.

    Reading and unpacking a weight costs more than multiplying by it, so ROWS tokens at a time share each one.
    Each warp (32 threads) makes MOE_COLUMNS columns alone. Were all 128 threads to share one column, most would idle:
    a column of 704 4-bit weights is only 22 reads of 16 bytes.
    With SWIGLU, a source row holds two halves of `k` values, and the input is silu(first) * second, or what ACT says.
    The block computes that input once, into `ready` (ROWS * MOE_MAX_FFN values), for its four warps.
    With 8-bit weights, `scales` holds one float32 per output column, or one float16 for every 32 weights ([n, k / 32]).
    With 4-bit weights the float16 scales follow the weights in `matrix`, and `scales` points there.
    """
    comptime VEC = 32 if W == DType.uint8 else 16 // size_of[Scalar[W]]()  # weights in 16 bytes
    var tid = Int(thread_idx.x)
    var lane = tid % 32
    var n0 = tile * MOE_TILE + tid // 32 * MOE_COLUMNS
    var weights = matrix.unsafe_offset(n0 * k)
    for first in range(start, start + rows, ROWS):
        var last = start + rows - 1  # when fewer than ROWS are left, the last one is computed again and not written
        var acc = SIMD[DType.float32, ROWS * MOE_COLUMNS](0)
        comptime if SWIGLU:
            barrier()  # the rows before are done with `ready`
            comptime for r in range(ROWS):
                var row = src.unsafe_offset(min(first + r, last) * 2 * k)
                for i0 in range(tid * 8, k, MOE_THREADS * 8):
                    var x = row.unsafe_offset(i0).unsafe_load[width=8, alignment=16]().cast[DType.float32]()
                    var up = row.unsafe_offset(k + i0).unsafe_load[width=8, alignment=16]().cast[DType.float32]()
                    x = _swiglu[ACT](x, up)
                    comptime for i in range(8):
                        ready[unsafe_offset=r * MOE_MAX_FFN + i0 + i] = x[i]
            barrier()
        for k0 in range(lane * VEC, k, 32 * VEC):
            var x = SIMD[DType.float32, ROWS * VEC](0)
            var sum = SIMD[DType.float32, ROWS](0)
            comptime for r in range(ROWS):
                comptime if SWIGLU:
                    comptime for i in range(VEC):
                        x[r * VEC + i] = ready[unsafe_offset=r * MOE_MAX_FFN + k0 + i]
                else:
                    var row = src.unsafe_offset(min(first + r, last) * k + k0).unsafe_load[width=VEC, alignment=16]().cast[DType.float32]()
                    comptime for i in range(VEC):
                        x[r * VEC + i] = row[i]
                comptime if W == DType.uint8:
                    comptime for i in range(VEC):
                        sum[r] += x[r * VEC + i]
            comptime for j in range(MOE_COLUMNS):
                var part = SIMD[DType.float32, ROWS](0)
                comptime if W == DType.uint8:
                    # A 4-bit w placed in a float's highest fraction bits makes 1 + w / 16 without a conversion. So
                    # sum(x * (w - 8)) = 16 * (sum(x * float) - 1.5 * sum(x)).
                    var words = matrix.unsafe_offset(((n0 + j) * k + k0) // 2).unsafe_bitcast[UInt32]().unsafe_load[width=4, alignment=16]()
                    comptime for i in range(VEC):
                        comptime at = 8 * (i % 4) + (4 if i >= 16 else 0)
                        var bits = words[i % 16 // 4]
                        comptime if at <= 19:
                            bits = bits << UInt32(19 - at)
                        else:
                            bits = bits >> UInt32(at - 19)
                        var w = bitcast[DType.float32]((bits & 0x780000) | 0x3F800000)
                        comptime for r in range(ROWS):
                            part[r] = x[r * VEC + i].fma(w, part[r])
                    part = 16 * part - 24 * sum
                else:
                    var w = weights.unsafe_offset(j * k + k0).unsafe_load[width=VEC, alignment=16]().cast[DType.float32]()
                    comptime for i in range(VEC):
                        comptime for r in range(ROWS):
                            part[r] = x[r * VEC + i].fma(w[i], part[r])
                comptime if S == DType.float16:
                    part *= scales[unsafe_offset=((n0 + j) * k + k0) // 32].cast[DType.float32]()
                comptime for r in range(ROWS):
                    acc[r * MOE_COLUMNS + j] += part[r]
        comptime for r in range(ROWS):
            comptime for j in range(MOE_COLUMNS):
                var total = warp.sum(acc[r * MOE_COLUMNS + j])
                if lane == 0 and first + r <= last:
                    comptime if W == DType.int8 and S == DType.float32:
                        total *= scales[unsafe_offset=n0 + j].cast[DType.float32]()
                    dst[unsafe_offset=(first + r) * n + n0 + j] = total.cast[dtype]()


@always_inline
def _rounded(k: Int) -> Int:
    """Bytes of `k` values rounded to 8 bits: every 32 have a float32 scale and an Int32, 8 times their sum."""
    return k + k // 32 * 8


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MOE_THREADS)))
@__name(t"expert_cache_round_{SWIGLU}")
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
    var most = Float32(0)
    comptime for j in range(4):
        var at = src.unsafe_offset(row * (2 * k if SWIGLU else k) + part * 32 + j * 8)
        var a = at.unsafe_load[width=8, alignment=16]().cast[DType.float32]()
        comptime if SWIGLU:
            a = _swiglu[ACT](a, at.unsafe_offset(k).unsafe_load[width=8, alignment=16]().cast[DType.float32]())
        comptime for l in range(8):
            x[j * 8 + l] = a[l]
            most = max(most, abs(a[l]))
    var scale = most / 127
    var by = 1 / scale if most > 0 else Float32(0)
    var whole = SIMD[DType.uint32, 8](0)
    var sum = Int32(0)
    comptime for l in range(32):
        var v = Int32(round(x[l] * by))
        sum += v
        whole[l // 4] |= (bitcast[DType.uint32](v) & 255) << UInt32(8 * (l % 4))
    var to = dst.unsafe_offset(row * Int(stride))
    comptime for j in range(2):
        to.unsafe_offset(part * 32 + 16 * j).unsafe_bitcast[UInt32]().unsafe_store[width=4, alignment=16](0, SIMD[DType.uint32, 4](whole[4 * j], whole[4 * j + 1], whole[4 * j + 2], whole[4 * j + 3]))
    to.unsafe_offset(k + part * 8).unsafe_bitcast[UInt32]().unsafe_store[width=2, alignment=8](0, SIMD[DType.uint32, 2](bitcast[DType.uint32](scale), bitcast[DType.uint32](8 * sum)))


@always_inline
def _dot4(a: UInt32, b: UInt32, sum: Int32) -> Int32:
    """Multiplies four pairs of 8-bit whole numbers and adds them to `sum`, in one instruction."""
    return inlined_assembly["dp4a.s32.s32 $0, $1, $2, $3;", Int32, constraints="=r,r,r,r", has_side_effect=False](a, b, sum)


@always_inline
def _mx4(codes: UInt32) -> UInt32:
    """The four MXFP4 weights in the lower 16 bits as four 8-bit whole numbers, plus 16 so that they stay positive.

    `prmt` looks four codes up in a table of 8 bytes at once. A code's highest bit, here the sign, makes it give the table
    byte's own sign instead, which is 0 for all of these: so the first line has the positive weights and the second the others.
    """
    comptime LOOK_UP = "prmt.b32 $0, $1, $2, $3;"
    var low = UInt32(0x03020100)
    var high = UInt32(0x0C080604)
    var plus = inlined_assembly[LOOK_UP, UInt32, constraints="=r,r,r,r", has_side_effect=False](low, high, codes)
    var minus = inlined_assembly[LOOK_UP, UInt32, constraints="=r,r,r,r", has_side_effect=False](low, high, codes ^ 0x8888)
    return plus + 0x10101010 - minus


@always_inline
def _gemv_whole[
    dtype: DType, //, ROWS: Int = SHARED_ROWS, MX: Bool = False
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
):
    """`_gemv_block` for many tokens and 4-bit weights, in whole numbers. `src` comes from `_round_kernel`, `stride` bytes a row.

    One instruction multiplies four pairs, where floats take one for each. ROWS tokens share each weight.
    With MX, `bias` holds a number to add to each output column. It is not read otherwise.
    """
    comptime RESULTS = ROWS * MOE_COLUMNS
    comptime assert RESULTS == 32 or RESULTS == 8, "one thread of a warp ends with each result"
    var tid = Int(thread_idx.x)
    var lane = tid % 32
    var n0 = tile * MOE_TILE + tid // 32 * MOE_COLUMNS
    var scales = matrix.unsafe_offset(n * k // 2).unsafe_bitcast[Float16]()
    for first in range(start, start + rows, ROWS):
        var last = start + rows - 1  # when fewer than ROWS are left, the last one is computed again and not written
        var acc = SIMD[DType.float32, RESULTS](0)
        for part in range(lane, k // 32, 32):
            var x = SIMD[DType.uint32, ROWS * 8](0)
            var scale = SIMD[DType.float32, ROWS](0)
            var sum = SIMD[DType.int32, ROWS](0)
            comptime for r in range(ROWS):
                var row = src.unsafe_offset(min(first + r, last) * stride)
                comptime for half in range(2):
                    var some = row.unsafe_offset(part * 32 + 16 * half).unsafe_bitcast[UInt32]().unsafe_load[width=4, alignment=16]()
                    comptime for i in range(4):
                        x[r * 8 + 4 * half + i] = some[i]
                var two = row.unsafe_offset(k + part * 8).unsafe_bitcast[UInt32]().unsafe_load[width=2, alignment=8]()
                scale[r] = bitcast[DType.float32](two[0])
                sum[r] = bitcast[DType.int32](two[1])
            comptime for j in range(MOE_COLUMNS):
                var words = matrix.unsafe_offset((n0 + j) * k // 2 + part * 16).unsafe_bitcast[UInt32]().unsafe_load[width=4, alignment=16]()
                var dot = SIMD[DType.int32, ROWS](0)
                comptime for i in range(4):
                    comptime if MX:
                        var first_four = _mx4(words[i])
                        var next_four = _mx4(words[i] >> 16)
                        comptime for r in range(ROWS):
                            dot[r] = _dot4(x[r * 8 + 2 * i], first_four, dot[r])
                            dot[r] = _dot4(x[r * 8 + 2 * i + 1], next_four, dot[r])
                    else:  # the low halves hold the first 16 weights, the high halves the others
                        var low = words[i] & 0x0F0F0F0F
                        var high = (words[i] >> 4) & 0x0F0F0F0F
                        comptime for r in range(ROWS):
                            dot[r] = _dot4(x[r * 8 + i], low, dot[r])
                            dot[r] = _dot4(x[r * 8 + 4 + i], high, dot[r])
                var s = scales[unsafe_offset=(n0 + j) * (k // 32) + part].cast[DType.float32]()
                comptime for r in range(ROWS):
                    acc[r * MOE_COLUMNS + j] = Float32(dot[r] - Int32(2 if MX else 1) * sum[r]).fma(scale[r] * s, acc[r * MOE_COLUMNS + j])  # the weights are stored plus 8, or plus 16
        # Adds up the 32 threads' parts of the results. Pairs of threads swap halves, so each step leaves half as many; at last each has one.
        comptime for step in range(5 if RESULTS == 32 else 3):
            comptime HALF = RESULTS >> (step + 1)
            var upper = lane & HALF != 0
            comptime for i in range(HALF):
                var keep = acc[i + HALF] if upper else acc[i]
                var give = acc[i] if upper else acc[i + HALF]
                acc[i] = keep + warp.shuffle_xor(give, UInt32(HALF))
        comptime if RESULTS == 8:  # four groups of 8 threads still have parts of the same results
            acc[0] += warp.shuffle_xor(acc[0], UInt32(8))
            acc[0] += warp.shuffle_xor(acc[0], UInt32(16))
        var row = first + lane // MOE_COLUMNS
        if row <= last and lane < RESULTS:
            var column = n0 + lane % MOE_COLUMNS
            comptime if MX:
                acc[0] += bias[unsafe_offset=column]
            dst[unsafe_offset=row * n + column] = acc[0].cast[dtype]()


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
