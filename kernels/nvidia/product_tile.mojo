"""Matrix products for many tokens on the GPU's matrix units (Tensor Cores), in 8-bit whole numbers.

One instruction multiplies 16 rows of 32 numbers by 8 columns of 32: 4,096 pairs for a warp, where `dp4a` in ../products/one_token.mojo does 128.
Our weights and rounded inputs have one scale for every 32 numbers, so each instruction covers exactly one scale on either side.
A block makes TILE rows by TILE columns of the result. It reads every weight once for all its rows, so memory is no longer what it waits for.

The layouts of the pieces each thread holds are those of `mma.sync.aligned.m16n8k32` and `ldmatrix` in NVIDIA's PTX manual;
`ld_matrix` and the way to write such an instruction come from MAX's open library (max/gpu/compute, Apache License v2.0 with LLVM Exceptions).
"""

from layout import TileTensor, row_major
from max.gpu import thread_idx
from max.gpu.compute.mma import ld_matrix
from max.gpu.sync import barrier
from std.memory import unsafe_stack_allocation

from .instructions import mma_s8
from ..products.numbers import _rounded, _swiglu, _write_rounded
from ..products.weights import ADDED, Group, Scales, TIMES, Weights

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
    return mma_s8(a, b)


@always_inline
def _product_tile[
    dtype: DType, //, Form: Weights, SHUFFLED: Int = 0, GATED: Bool = False, ACT: StaticString = "silu"
](
    dst: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    src: ImmPointer[UInt8, ImmUntrackedOrigin],
    stride: Int,
    weights: ImmPointer[UInt8, ImmUntrackedOrigin],
    scales: Scales,
    start: Int,
    rows: Int,
    tile: Int,
    n: Int,
    k: Int,
    bias: ImmPointer[Float32, ImmUntrackedOrigin],
    order: ImmPointer[UInt32, ImmUntrackedOrigin],
):
    """Computes TILE output columns of `weights` ([n, k], in the given Form) times the `rows` tokens from `start`.

    `src` comes from `_round_kernel` in ../products/one_token.mojo, `stride` bytes a row. `k` is a multiple of 64, with Q4_K of 256.
    `bias` holds a number to add to each output column, if Form.BESIDE is ADDED, or the one that multiplies them, if it is TIMES. It is not
    read otherwise.
    With SHUFFLED, row i of the result belongs to row `order[i] / SHUFFLED` of `src`. Otherwise `order` is not read.
    With GATED, the columns are half from the first and half from the second half of the `n`, and what is written is not the result
    but the input of the next product: ACT joins the halves (`_swiglu`), and the numbers are rounded as `_round_kernel` does.
    """
    comptime BITS = Form.BITS
    comptime LESS = Form.LESS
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
    var x_scale = TileTensor(
        unsafe_stack_allocation[DEPTH * TILE_ROWS, Float32, address_space=.shared, alignment=16](),
        row_major[DEPTH, TILE_ROWS](),
    )
    var w_scale = TileTensor(
        unsafe_stack_allocation[DEPTH * TILE, Float32, address_space=.shared, alignment=16](),
        row_major[DEPTH, TILE](),
    )
    var x_sum = TileTensor(
        unsafe_stack_allocation[DEPTH * TILE_ROWS if LESS else 1, Float32, address_space=.shared, alignment=16](),
        row_major[DEPTH if LESS else 1, TILE_ROWS if LESS else 1](),
    )
    var w_less = TileTensor(
        unsafe_stack_allocation[DEPTH * TILE if LESS else 1, Float32, address_space=.shared, alignment=16](),
        row_major[DEPTH if LESS else 1, TILE if LESS else 1](),
    )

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
                    var two = Form.scale(scales, groups, column, g)
                    by_w[e] = two[0]
                    comptime if LESS or Form.HALVES:
                        by_w[W_EACH + e] = two[1]
            return x, w, by_x, by_w

        var next = carry(0)
        for part in range(0, groups, DEPTH):
            barrier()  # the pieces before are used up
            comptime for e in range(X_EACH):
                var piece = tid * X_EACH + e
                comptime for h in range(2):
                    var at = ((2 * (piece % DEPTH) + h) * TILE_ROWS + piece // DEPTH) * HALF_GROUP
                    xs.unsafe_offset(at).unsafe_bitcast[UInt32]().unsafe_store[width=4, alignment=16](0, SIMD[DType.uint32, 4](next[0][8 * e + 4 * h], next[0][8 * e + 4 * h + 1], next[0][8 * e + 4 * h + 2], next[0][8 * e + 4 * h + 3]))
                x_scale[piece % DEPTH, piece // DEPTH] = next[2][e]
                comptime if LESS:
                    x_sum[piece % DEPTH, piece // DEPTH] = next[2][X_EACH + e]
            comptime for e in range(W_EACH):
                var piece = tid * W_EACH + e
                var codes = Group(0)
                comptime for i in range(8):
                    codes[i] = next[1][8 * e + i]
                var w: Group
                var by = next[3][e]
                comptime if Form.HALVES:
                    w, by = Form.evened(codes, SIMD[DType.float32, 2](by, next[3][W_EACH + e]))
                else:
                    w = Form.signed(codes)
                comptime for h in range(2):
                    var at = ((2 * (piece % DEPTH) + h) * TILE + piece // DEPTH) * HALF_GROUP
                    ws.unsafe_offset(at).unsafe_bitcast[UInt32]().unsafe_store[width=4, alignment=16](0, SIMD[DType.uint32, 4](w[4 * h], w[4 * h + 1], w[4 * h + 2], w[4 * h + 3]))
                w_scale[piece % DEPTH, piece // DEPTH] = by
                comptime if LESS:
                    w_less[piece % DEPTH, piece // DEPTH] = next[3][W_EACH + e]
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
                        var col = warp_columns + 8 * j + lane % 4 * 2
                        by[2 * j] = w_scale[g, col]
                        by[2 * j + 1] = w_scale[g, col + 1]
                        comptime if LESS:
                            less[2 * j] = w_less[g, col]
                            less[2 * j + 1] = w_less[g, col + 1]
                    comptime for m in range(WARP_ROWS // 16):
                        if warp_rows + 16 * m < left:
                            var at = (((2 * g + lane // 16) * TILE_ROWS) + warp_rows + 16 * m + lane // 8 % 2 * 8 + lane % 8) * HALF_GROUP
                            var a = ld_matrix[4](xs.unsafe_offset(at).unsafe_bitcast[UInt32]().as_imm())
                            var upper = x_scale[g, warp_rows + 16 * m + lane // 4]
                            var lower = x_scale[g, warp_rows + 16 * m + 8 + lane // 4]
                            var upper_sum = Float32(0)
                            var lower_sum = Float32(0)
                            comptime if LESS:
                                upper_sum = x_sum[g, warp_rows + 16 * m + lane // 4]
                                lower_sum = x_sum[g, warp_rows + 16 * m + 8 + lane // 4]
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
                        comptime if Form.BESIDE == ADDED:
                            two[0] += bias[unsafe_offset=column_of(c)]
                            two[1] += bias[unsafe_offset=column_of(c + 1)]
                        comptime if Form.BESIDE == TIMES:
                            two *= bias[]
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
