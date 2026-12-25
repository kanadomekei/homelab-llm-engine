"""Matrix products for many tokens on the GPU's matrix units (Tensor Cores), in 8-bit whole numbers.

One instruction multiplies 16 rows of 32 numbers by 8 columns of 32: 4,096 pairs for a warp, where `dp4a` in product.mojo does 128.
Our weights and rounded inputs have one scale for every 32 numbers, so each instruction covers exactly one scale on either side.
A block makes TILE rows by TILE columns of the result. It reads every weight once for all its rows, so memory is no longer what it waits for.

The layouts of the pieces each thread holds are those of `mma.sync.aligned.m16n8k32` and `ldmatrix` in NVIDIA's PTX manual;
`ld_matrix` and the way to write such an instruction come from MAX's open library (max/gpu/compute, Apache License v2.0 with LLVM Exceptions).
"""

from max.gpu import thread_idx
from max.gpu.compute.mma import ld_matrix
from max.gpu.sync import barrier
from std.memory import bitcast, unsafe_stack_allocation
from std.sys import _RegisterPackType, inlined_assembly

from .numbers import MXFP4, Q4_0, Q4_K, _rounded, _scale_and_less, _swiglu, _write_rounded

comptime TILE_ROWS = 64  # rows (tokens) and columns of a block's piece of the result
comptime TILE = 64
comptime WARP_ROWS = 32  # a warp's share of them
comptime WARP_COLUMNS = 32
comptime TILE_THREADS = 32 * (TILE_ROWS // WARP_ROWS) * (TILE // WARP_COLUMNS)
comptime DEPTH = 4  # groups of 32 numbers taken into shared memory at a time
comptime HALF_GROUP = 16  # bytes that a thread moves at once
comptime X_EACH = TILE_ROWS * DEPTH // TILE_THREADS  # groups of the inputs and of the weights that each thread takes there
comptime W_EACH = TILE * DEPTH // TILE_THREADS


@always_inline
def _multiply(a: SIMD[DType.uint32, 4], b: SIMD[DType.uint32, 2]) -> SIMD[DType.int32, 4]:
    """[16, 32] times [32, 8] in signed 8-bit whole numbers, by a whole warp. Each thread holds a piece of the two and of the result."""
    var r = inlined_assembly[
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        _RegisterPackType[Int32, Int32, Int32, Int32],
        constraints="=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r",
        has_side_effect=False,
    ](a[0], a[1], a[2], a[3], b[0], b[1], Int32(0), Int32(0), Int32(0), Int32(0))
    return SIMD[DType.int32, 4](r[0], r[1], r[2], r[3])


@always_inline
def _mx_signed(codes: UInt32) -> UInt32:
    """The four MXFP4 weights in the lower 16 bits as four signed bytes. See `_mx4` in product.mojo for the table."""
    comptime LOOK_UP = "prmt.b32 $0, $1, $2, $3;"
    var low = UInt32(0x03020100)
    var high = UInt32(0x0C080604)
    var plus = inlined_assembly[LOOK_UP, UInt32, constraints="=r,r,r,r", has_side_effect=False](low, high, codes)
    var minus = inlined_assembly[LOOK_UP, UInt32, constraints="=r,r,r,r", has_side_effect=False](low, high, codes ^ 0x8888)
    # Byte by byte plus - minus. The highest bit of each byte is kept out of the way of borrows.
    return ((plus | 0x80808080) - minus) ^ 0x80808080


@always_inline
def _product_tile[
    dtype: DType, //, BITS: Int, FORM: Int = Q4_0, SHUFFLED: Int = 0, GATED: Bool = False, ACT: Int = 0
](
    dst: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    src: ImmPointer[UInt8, ImmUntrackedOrigin],
    stride: Int,
    weights: ImmPointer[UInt8, ImmUntrackedOrigin],
    scales: ImmPointer[Float16, ImmUntrackedOrigin],
    start: Int,
    rows: Int,
    tile: Int,
    n: Int,
    k: Int,
    bias: ImmPointer[Float32, ImmUntrackedOrigin],
    order: ImmPointer[UInt32, ImmUntrackedOrigin],
):
    """Computes TILE output columns of `weights` ([n, k], in 4 or 8 BITS) times the `rows` tokens from `start`.

    `src` comes from `_round_kernel` in product.mojo, `stride` bytes a row. `scales` is [n, k / 32]. `k` is a multiple of 64.
    FORM is the form of 4-bit weights. With Q4_K, `scales` is [n, k / 256] blocks of 16 bytes, and `k` a multiple of 256.
    With MXFP4, `bias` holds a number to add to each output column. It is not read otherwise.
    With SHUFFLED, row i of the result belongs to row `order[i] / SHUFFLED` of `src`. Otherwise `order` is not read.
    With GATED, the columns are half from the first and half from the second half of the `n`, and what is written is not the result
    but the input of the next product: ACT joins the halves (`_swiglu`), and the numbers are rounded as `_round_kernel` does.
    """
    comptime assert BITS == 8 or BITS == 4
    comptime LESS = BITS == 4 and FORM == Q4_K  # a weight is scale * number - less, so a product needs the inputs' sums too
    var tid = Int(thread_idx.x)
    var lane = tid % 32
    var warp_rows = tid // 32 // (TILE // WARP_COLUMNS) * WARP_ROWS  # the first of this warp's rows, and of its columns
    var warp_columns = tid // 32 % (TILE // WARP_COLUMNS) * WARP_COLUMNS
    var n0 = tile * TILE
    comptime HALF = TILE // 2

    @always_inline
    def column_of(c: Int) {imm} -> Int:
        """Which column of the matrix is column `c` of this block's piece."""
        comptime if GATED:
            return tile * HALF + c if c < HALF else n // 2 + tile * HALF + c - HALF
        return n0 + c

    var groups = k // 32
    # In shared memory every half group of all rows lies together: then the 8 rows that `ld_matrix` reads at once are 128 bytes in a row.
    var xs = unsafe_stack_allocation[2 * DEPTH * (TILE_ROWS + TILE) * HALF_GROUP, UInt8, address_space=.shared, alignment=16]()
    var ws = xs.unsafe_offset(2 * DEPTH * TILE_ROWS * HALF_GROUP)
    var x_scale = unsafe_stack_allocation[DEPTH * TILE_ROWS, Float32, address_space=.shared, alignment=16]()
    var w_scale = unsafe_stack_allocation[DEPTH * TILE, Float32, address_space=.shared, alignment=16]()
    var x_sum = unsafe_stack_allocation[DEPTH * TILE_ROWS if LESS else 1, Float32, address_space=.shared, alignment=16]()
    var w_less = unsafe_stack_allocation[DEPTH * TILE if LESS else 1, Float32, address_space=.shared, alignment=16]()

    for first in range(start, start + rows, TILE_ROWS):
        var left = start + rows - first  # when fewer than TILE_ROWS are left, the last one fills the rest and is not written
        comptime RESULTS = WARP_ROWS * WARP_COLUMNS // 32
        var acc = SIMD[DType.float32, RESULTS](0)

        @always_inline
        def carry(part: Int) {imm} -> Tuple[SIMD[DType.uint32, 8 * X_EACH], SIMD[DType.uint32, 8 * W_EACH], SIMD[DType.float32, 2 * X_EACH], SIMD[DType.float32, 2 * W_EACH]]:
            """What this thread takes from global to shared memory."""
            var x = SIMD[DType.uint32, 8 * X_EACH](0)
            var w = SIMD[DType.uint32, 8 * W_EACH](0)
            var by_x = SIMD[DType.float32, 2 * X_EACH](0)  # scales, then sums
            var by_w = SIMD[DType.float32, 2 * W_EACH](0)  # scales, then what is taken away
            comptime for e in range(X_EACH):
                var piece = tid * X_EACH + e
                var g = part + piece % DEPTH
                if g < groups:
                    var at = first + min(piece // DEPTH, left - 1)
                    comptime if SHUFFLED > 0:
                        at = Int(order[unsafe_offset=at]) // SHUFFLED
                    var row = src.unsafe_offset(at * stride)
                    comptime for h in range(2):
                        var a = row.unsafe_offset(g * 32 + h * HALF_GROUP).unsafe_bitcast[UInt32]().unsafe_load[width=4, alignment=16]()
                        comptime for i in range(4):
                            x[8 * e + 4 * h + i] = a[i]
                    by_x[e] = row.unsafe_offset(k + g * 8).unsafe_bitcast[Float32]()[]
                    comptime if LESS:
                        by_x[X_EACH + e] = by_x[e] * Float32(row.unsafe_offset(k + g * 8 + 4).unsafe_bitcast[Int32]()[]) / 8
            comptime for e in range(W_EACH):
                var piece = tid * W_EACH + e
                var g = part + piece % DEPTH
                if g < groups:
                    var column = column_of(piece // DEPTH)
                    comptime for h in range(BITS // 4):
                        var b = weights.unsafe_offset(column * k * BITS // 8 + g * 4 * BITS + h * HALF_GROUP).unsafe_bitcast[UInt32]().unsafe_load[width=4, alignment=16]()
                        comptime for i in range(4):
                            w[8 * e + 4 * h + i] = b[i]
                    comptime if LESS:
                        var four = scales.unsafe_bitcast[UInt32]().unsafe_offset((column * (groups // 8) + g // 8) * 4).unsafe_load[width=4, alignment=16]()
                        var two = _scale_and_less(four, g)
                        by_w[e] = two[0]
                        by_w[W_EACH + e] = two[1]
                    else:
                        by_w[e] = scales[unsafe_offset=column * groups + g].cast[DType.float32]()
            return x, w, by_x, by_w

        var next = carry(0)
        for part in range(0, groups, DEPTH):
            barrier()  # the pieces before are used up
            comptime for e in range(X_EACH):
                var piece = tid * X_EACH + e
                comptime for h in range(2):
                    var at = ((2 * (piece % DEPTH) + h) * TILE_ROWS + piece // DEPTH) * HALF_GROUP
                    xs.unsafe_offset(at).unsafe_bitcast[UInt32]().unsafe_store[width=4, alignment=16](0, SIMD[DType.uint32, 4](next[0][8 * e + 4 * h], next[0][8 * e + 4 * h + 1], next[0][8 * e + 4 * h + 2], next[0][8 * e + 4 * h + 3]))
                x_scale[unsafe_offset=piece % DEPTH * TILE_ROWS + piece // DEPTH] = next[2][e]
                comptime if LESS:
                    x_sum[unsafe_offset=piece % DEPTH * TILE_ROWS + piece // DEPTH] = next[2][X_EACH + e]
            comptime for e in range(W_EACH):
                var piece = tid * W_EACH + e
                var w = SIMD[DType.uint32, 8](0)
                comptime for i in range(4):
                    var code = next[1][8 * e + i]
                    comptime if BITS == 8:
                        w[i] = code
                        w[4 + i] = next[1][8 * e + 4 + i]
                    elif FORM == MXFP4:  # in order, two in each byte
                        w[2 * i] = _mx_signed(code)
                        w[2 * i + 1] = _mx_signed(code >> 16)
                    elif FORM == Q4_K:  # as below, but stored as they are
                        w[i] = code & 0x0F0F0F0F
                        w[4 + i] = (code >> 4) & 0x0F0F0F0F
                    else:  # the low halves hold the first 16 weights, the high halves the others; stored plus 8
                        w[i] = ((code & 0x0F0F0F0F) | 0x80808080) - 0x08080808 ^ 0x80808080
                        w[4 + i] = (((code >> 4) & 0x0F0F0F0F) | 0x80808080) - 0x08080808 ^ 0x80808080
                comptime for h in range(2):
                    var at = ((2 * (piece % DEPTH) + h) * TILE + piece // DEPTH) * HALF_GROUP
                    ws.unsafe_offset(at).unsafe_bitcast[UInt32]().unsafe_store[width=4, alignment=16](0, SIMD[DType.uint32, 4](w[4 * h], w[4 * h + 1], w[4 * h + 2], w[4 * h + 3]))
                w_scale[unsafe_offset=piece % DEPTH * TILE + piece // DEPTH] = next[3][e]
                comptime if LESS:
                    w_less[unsafe_offset=piece % DEPTH * TILE + piece // DEPTH] = next[3][W_EACH + e]
            barrier()
            if part + DEPTH < groups:  # on their way while the pieces here are multiplied
                next = carry(part + DEPTH)

            comptime for g in range(DEPTH):
                if part + g < groups:
                    # `ld_matrix` gives four pieces of 8 rows by 16 bytes; threads 8 * i to 8 * i + 7 name the rows of piece i.
                    var b = SIMD[DType.uint32, WARP_COLUMNS // 4](0)
                    var by = SIMD[DType.float32, WARP_COLUMNS // 4](0)
                    var less = SIMD[DType.float32, WARP_COLUMNS // 4](0)
                    comptime for j in range(WARP_COLUMNS // 16):
                        var at = (((2 * g + lane // 8 % 2) * TILE) + warp_columns + 16 * j + lane // 16 * 8 + lane % 8) * HALF_GROUP
                        var piece = ld_matrix[4](ws.unsafe_offset(at).unsafe_bitcast[UInt32]().as_imm())
                        comptime for i in range(4):
                            b[4 * j + i] = piece[i]
                    comptime for j in range(WARP_COLUMNS // 8):
                        var at = g * TILE + warp_columns + 8 * j + lane % 4 * 2
                        var two = w_scale.unsafe_offset(at).unsafe_load[width=2, alignment=8]()
                        by[2 * j] = two[0]
                        by[2 * j + 1] = two[1]
                        comptime if LESS:
                            two = w_less.unsafe_offset(at).unsafe_load[width=2, alignment=8]()
                            less[2 * j] = two[0]
                            less[2 * j + 1] = two[1]
                    comptime for m in range(WARP_ROWS // 16):
                        if warp_rows + 16 * m < left:
                            var at = (((2 * g + lane // 16) * TILE_ROWS) + warp_rows + 16 * m + lane // 8 % 2 * 8 + lane % 8) * HALF_GROUP
                            var a = ld_matrix[4](xs.unsafe_offset(at).unsafe_bitcast[UInt32]().as_imm())
                            var upper = x_scale[unsafe_offset=g * TILE_ROWS + warp_rows + 16 * m + lane // 4]
                            var lower = x_scale[unsafe_offset=g * TILE_ROWS + warp_rows + 16 * m + 8 + lane // 4]
                            var upper_sum = Float32(0)
                            var lower_sum = Float32(0)
                            comptime if LESS:
                                upper_sum = x_sum[unsafe_offset=g * TILE_ROWS + warp_rows + 16 * m + lane // 4]
                                lower_sum = x_sum[unsafe_offset=g * TILE_ROWS + warp_rows + 16 * m + 8 + lane // 4]
                            comptime for j in range(WARP_COLUMNS // 8):
                                comptime to = m * WARP_COLUMNS // 2 + 4 * j
                                var d = _multiply(a, SIMD[DType.uint32, 2](b[2 * j], b[2 * j + 1])).cast[DType.float32]()
                                comptime for i in range(2):
                                    acc[to + i] = (d[i] * upper).fma(by[2 * j + i], acc[to + i])
                                    acc[to + 2 + i] = (d[2 + i] * lower).fma(by[2 * j + i], acc[to + 2 + i])
                                    comptime if LESS:
                                        acc[to + i] = (-upper_sum).fma(less[2 * j + i], acc[to + i])
                                        acc[to + 2 + i] = (-lower_sum).fma(less[2 * j + i], acc[to + 2 + i])

        comptime if GATED:
            barrier()  # the last pieces are used up, and their place is free for the result
            comptime assert 2 * DEPTH * (TILE_ROWS + TILE) * HALF_GROUP >= 4 * TILE_ROWS * TILE, "no room for the result"
        comptime for m in range(WARP_ROWS // 16):
            comptime for half in range(2):
                var r = warp_rows + 16 * m + 8 * half + lane // 4
                if r < left:
                    comptime for j in range(WARP_COLUMNS // 8):
                        var c = warp_columns + 8 * j + lane % 4 * 2
                        var two = acc.slice[2, offset=m * WARP_COLUMNS // 2 + 4 * j + 2 * half]()
                        comptime if FORM == MXFP4:
                            two[0] += bias[unsafe_offset=column_of(c)]
                            two[1] += bias[unsafe_offset=column_of(c + 1)]
                        comptime if GATED:
                            xs.unsafe_bitcast[Float32]().unsafe_offset(r * TILE + c).unsafe_store[width=2, alignment=8](0, two)
                        else:
                            dst[unsafe_offset=(first + r) * n + n0 + c] = two[0].cast[dtype]()
                            dst[unsafe_offset=(first + r) * n + n0 + c + 1] = two[1].cast[dtype]()
        comptime if GATED:
            barrier()
            if tid < left and tid < TILE_ROWS:
                var x = SIMD[DType.float32, 32](0)
                var result = xs.unsafe_bitcast[Float32]().unsafe_offset(tid * TILE)
                comptime for i in range(4):
                    var gate = SIMD[DType.float32, 8](0)
                    var up = SIMD[DType.float32, 8](0)
                    comptime for l in range(2):
                        gate = gate.insert[offset=4 * l](result.unsafe_offset(8 * i + 4 * l).unsafe_load[width=4, alignment=16]())
                        up = up.insert[offset=4 * l](result.unsafe_offset(HALF + 8 * i + 4 * l).unsafe_load[width=4, alignment=16]())
                    x = x.insert[offset=8 * i](_swiglu[ACT](gate, up))
                _write_rounded(dst.unsafe_bitcast[UInt8]().unsafe_offset((first + tid) * _rounded(n // 2)), n // 2, tile, x)
