"""Attention on the GPU's matrix units (Tensor Cores).

SHARE heads have the same keys and values, so a block computes them together and reads every key once for all.
- Many new tokens: a block takes MANY_ROWS queries, that is MANY_ROWS / SHARE tokens. If that leaves a rest, some rows do nothing.
- One new token: a block takes a part of the positions, so that all of the GPU has work. `_join_kernel` then puts the parts together.

A block goes through the positions SPAN at a time: scores = queries x keys, then weights x values,
and corrects the result so far whenever a higher score turns up. Both products are `mma.sync.aligned.m16n8k16`, by way of MAX's open
library (max/gpu/compute, Apache License v2.0 with LLVM Exceptions), which also explains the layouts of the pieces a thread holds.
"""

import max.gpu.primitives.warp as warp
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.compute.mma import ld_matrix, mma
from max.gpu.sync import barrier
from std.math import exp, sqrt
from std.memory import unsafe_stack_allocation
from std.sys.info import is_nvidia_gpu
from std.utils import StaticTuple

comptime HIDDEN = Float32(-1e30)  # the score of a position that a token must not see
comptime MANY_ROWS = 64  # queries of a block, if there are many tokens
comptime MANY_WARP_ROWS = 32  # and of a warp, which takes one of PARTS parts of the positions, then of the values
comptime PARTS = 4
comptime MOST_BLOCKS = 128  # for one token
comptime JOIN_THREADS = 128
comptime DIMS = 64  # numbers of a key, query or value in shared memory at a time
comptime PIECES = DIMS // 8  # a thread moves 8 numbers at once


@always_inline
def _threads(many: Bool) -> Int:
    return 32 * PARTS * (MANY_ROWS // MANY_WARP_ROWS if many else 1)


@always_inline
def _span[HEAD: Int]() -> Int:
    return 128 if HEAD <= 64 else 64


@always_inline
def _positions_each[SPAN: Int](positions: Int, blocks: Int) -> Int:
    """How many positions each block takes when several share them."""
    return ((positions + SPAN - 1) // SPAN + blocks - 1) // blocks * SPAN


@always_inline
def _most(x: Float32) -> Float32:
    """The highest of the four threads that hold the same rows."""
    var a = max(x, warp.shuffle_xor(x, UInt32(1)))
    return max(a, warp.shuffle_xor(a, UInt32(2)))


@always_inline
def _add_product[
    SIZE: Int, //, AT: Int, WIDE: Int
](mut sums: SIMD[DType.float32, SIZE], a: SIMD[DType.bfloat16, 8], b: SIMD[DType.bfloat16, 4]):
    """Adds [16, 16] times [16, 8]. A thread's two results in the upper eight rows are at AT, those in the lower eight WIDE further."""
    var old = SIMD[DType.float32, 4](sums[AT], sums[AT + 1], sums[AT + WIDE], sums[AT + WIDE + 1])
    var new = old
    mma(new, a, b, old)
    sums[AT] = new[0]
    sums[AT + 1] = new[1]
    sums[AT + WIDE] = new[2]
    sums[AT + WIDE + 1] = new[3]


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(_threads(MANY))))
@__name(t"attention_step_{HEAD}_{MANY}_{KV}")
def _kernel[
    HEAD: Int, SHARE: Int, SCALED: Bool, SINKS: Bool, CHOSEN: Bool, MANY: Bool, KV: DType = DType.bfloat16, AWAY: Int = 0
](
    y: MutPointer[BFloat16, MutUntrackedOrigin],
    pieces: MutPointer[Float32, MutUntrackedOrigin],
    q: ImmPointer[BFloat16, ImmUntrackedOrigin],
    kv: ImmPointer[Scalar[KV], ImmUntrackedOrigin],
    tokens_arg: Int32,
    heads_arg: Int32,
    kv_heads_arg: Int32,
    held_arg: Int32,
    start_at: ImmPointer[Int64, ImmUntrackedOrigin],
    window_arg: Int32,
    sinks: ImmPointer[Float32, ImmUntrackedOrigin],
    seen: ImmPointer[UInt16, ImmUntrackedOrigin],
    words: Int32,
    asks: ImmPointer[Float32, ImmUntrackedOrigin],
    table: ImmPointer[Float32, ImmUntrackedOrigin],
    extent: Int32,
):
    """With MANY it writes `y`, otherwise `pieces` for `_join`.

    With SINKS, each head has one more score to share its weights with, that of a position whose value is 0.
    With AWAY, a score also depends on how far away the position is: `table` has AWAY numbers for each distance below `extent`, which are
    multiplied by those in `asks` [tokens, heads, AWAY] and added up. `sinks` is then [tokens, heads].
    With CHOSEN, `seen` has `words` numbers for each token, with a bit for every 4 positions: whether the token sees them. That needs `window` 0.
    `held` positions fit in `kv`; position p is at p modulo `held`.
    """
    comptime assert is_nvidia_gpu(), "there is no attention for this maker's GPUs yet: see kernels/device.mojo"
    comptime ROWS = MANY_ROWS if MANY else 16
    comptime WARP_ROWS = MANY_WARP_ROWS if MANY else 16
    comptime EIGHTS = WARP_ROWS // 8  # a thread holds one row of every eight
    comptime assert ROWS >= SHARE, "too many heads share their keys"
    comptime THREADS = _threads(MANY)
    comptime SPAN = _span[HEAD]()
    comptime EACH = SPAN * PIECES // THREADS  # pieces of the keys, or of the values, that a thread moves
    comptime QUERY_EACH = ROWS * PIECES // THREADS
    comptime assert HEAD % DIMS == 0, "the head size must be a multiple of 64"
    var tid = Int(thread_idx.x)
    var lane = tid % 32
    var warp_row = tid // 32 // PARTS * WARP_ROWS  # the first of this warp's rows
    var part = tid // 32 % PARTS
    var heads = Int(heads_arg)
    var kv_heads = Int(kv_heads_arg)
    # A row is a query: SHARE heads of the first token, then of the next.
    var group = Int(block_idx.x) % kv_heads
    var number = Int(block_idx.x) // kv_heads  # which tokens, or which positions
    var first = number * (ROWS // SHARE) if MANY else 0
    var tokens = min(ROWS // SHARE, Int(tokens_arg) - first) if MANY else 1
    var rows = tokens * SHARE  # those beyond are computed like the last one and not written
    var at = Int(start_at[unsafe_offset=0]) + first  # the first token's position
    var end = at + tokens
    var held = Int(held_arg)
    if window_arg == 0 and end > held:
        return
    var window = Int(window_arg) if window_arg > 0 else end
    var begin = max(0, at + 1 - window)
    comptime if not MANY:
        var each = _positions_each[SPAN](end - begin, MOST_BLOCKS // kv_heads)
        begin += number * each
        end = min(end, begin + each)
        if begin >= end:
            return
    var stride = kv_heads * HEAD
    var keys = kv.unsafe_offset(group * HEAD)
    var values = keys.unsafe_offset(held * stride)

    # Every 8 numbers of all rows lie together: then the 8 rows that `ld_matrix` reads at once are 128 bytes in a row.
    var qs = unsafe_stack_allocation[PIECES * ROWS * 8, BFloat16, address_space=.shared, alignment=16]()
    var ks = unsafe_stack_allocation[PIECES * SPAN * 8, BFloat16, address_space=.shared, alignment=16]()  # the keys, then the values
    var weights = unsafe_stack_allocation[SPAN * ROWS, BFloat16, address_space=.shared, alignment=16]()
    var top = unsafe_stack_allocation[ROWS * PARTS, Float32, address_space=.shared]()

    # This thread's rows, the same in all its pieces of scores and values.
    var row = SIMD[DType.int32, EIGHTS](0)
    comptime for r in range(EIGHTS):
        row[r] = Int32(warp_row + 8 * r + lane // 4)
    comptime SCORES = SPAN // PARTS // 8  # products of 8 columns for a warp's scores
    comptime COLUMNS = DIMS // PARTS // 8  # and for its values, of DIMS numbers
    comptime VALUES = HEAD // DIMS * COLUMNS * 2  # numbers of the result a thread holds for each of its rows
    var acc = SIMD[DType.float32, EIGHTS * VALUES](0)
    var best = SIMD[DType.float32, EIGHTS](HIDDEN)
    var total = SIMD[DType.float32, EIGHTS](0)
    comptime if SINKS and MANY:
        comptime for r in range(EIGHTS):
            comptime if AWAY > 0:
                var query = min(Int(row[r]), rows - 1)
                best[r] = sinks[unsafe_offset=(first + query // SHARE) * heads + group * SHARE + query % SHARE]
            else:
                best[r] = sinks[unsafe_offset=group * SHARE + Int(row[r]) % SHARE]
        if part == 0 and lane % 4 == 0:
            total = SIMD[DType.float32, EIGHTS](1)

    var asked = SIMD[DType.float32, EIGHTS * AWAY if AWAY else 1](0)  # what each of its rows asks of a distance
    comptime if AWAY > 0:
        comptime for r in range(EIGHTS):
            var query = min(Int(row[r]), rows - 1)
            var source = asks.unsafe_offset(((first + query // SHARE) * heads + group * SHARE + query % SHARE) * AWAY)
            comptime for i in range(AWAY // 4):
                asked = asked.insert[offset=r * AWAY + 4 * i](source.unsafe_offset(4 * i).unsafe_load[width=4, alignment=16]())

    @always_inline
    def fetch(source: ImmPointer[Scalar[KV], ImmUntrackedOrigin], p0: Int, d0: Int) {imm} -> SIMD[DType.bfloat16, 8 * EACH]:
        """This thread's pieces of DIMS numbers of the keys or values at SPAN positions."""
        comptime ALIGN = 16 if KV == DType.bfloat16 else 8
        var out = SIMD[DType.bfloat16, 8 * EACH](0)
        var turned = p0 % held  # a division of 64-bit numbers is slow: only one, not one for each piece
        comptime for e in range(EACH):
            var piece = tid * EACH + e
            var on = piece // PIECES
            if p0 + on < end:
                var a = source.unsafe_offset((turned + on - (held if turned + on >= held else 0)) * stride + d0 + 8 * (piece % PIECES)).unsafe_load[width=8, alignment=ALIGN]().cast[DType.bfloat16]()
                comptime for i in range(8):
                    out[8 * e + i] = a[i]
        return out

    @always_inline
    def put(pieces: SIMD[DType.bfloat16, 8 * EACH]) {imm}:
        comptime for e in range(EACH):
            var piece = tid * EACH + e
            ks.unsafe_offset((piece % PIECES * SPAN + piece // PIECES) * 8).unsafe_store[width=8, alignment=16](0, pieces.slice[8, offset=8 * e]())

    @always_inline
    def put_queries(d0: Int) {imm}:
        comptime for e in range(QUERY_EACH):
            var piece = tid * QUERY_EACH + e
            var query = min(piece // PIECES, rows - 1)
            var source = q.unsafe_offset(((first + query // SHARE) * heads + group * SHARE + query % SHARE) * HEAD + d0 + 8 * (piece % PIECES))
            qs.unsafe_offset((piece % PIECES * ROWS + piece // PIECES) * 8).unsafe_store[width=8, alignment=16](0, source.unsafe_load[width=8, alignment=16]())

    var key = fetch(keys, begin, 0)
    for p0 in range(begin, end, SPAN):
        var value = fetch(values, p0, 0)  # on its way while the keys are at work
        # 1. The scores: [row, column of its piece] in `score`.
        comptime WIDE = 2 * SCORES
        var score = SIMD[DType.float32, EIGHTS * WIDE](0)
        comptime for c in range(HEAD // DIMS):
            comptime if c > 0:
                key = fetch(keys, p0, c * DIMS)
            barrier()
            if HEAD > DIMS or p0 == begin:
                put_queries(c * DIMS)
            put(key)
            barrier()
            comptime for d in range(DIMS // 16):
                var b = SIMD[DType.bfloat16, 4 * SCORES](0)
                comptime for j in range(SCORES // 2):
                    b = b.insert[offset=8 * j](ld_matrix[8](ks.unsafe_offset(((2 * d + lane // 8 % 2) * SPAN + part * (SPAN // PARTS) + 16 * j + lane // 16 * 8 + lane % 8) * 8).as_imm()))
                comptime for m in range(WARP_ROWS // 16):
                    var a = ld_matrix[8](qs.unsafe_offset(((2 * d + lane // 16) * ROWS + warp_row + 16 * m + lane // 8 % 2 * 8 + lane % 8) * 8).as_imm())
                    comptime for j in range(SCORES):
                        _add_product[2 * m * WIDE + 2 * j, WIDE](score, a, b.slice[4, offset=4 * j]())
        comptime if SCALED:
            score *= 1 / sqrt(Float32(HEAD))
        # 2. The highest score of each row, and the weights.
        comptime for r in range(EIGHTS):
            var high = HIDDEN
            var mine = at + min(Int(row[r]), rows - 1) // SHARE
            var bits = Int32(-1)
            comptime if CHOSEN:
                comptime assert SPAN == 64, "a number of `seen` is for 64 positions"
                bits = seen[unsafe_offset=(first + min(Int(row[r]), rows - 1) // SHARE) * Int(words) + p0 // 64].cast[DType.int32]()
            comptime for i in range(WIDE):
                var p = p0 + part * (SPAN // PARTS) + 8 * (i // 2) + lane % 4 * 2 + i % 2
                var hidden = False
                comptime if CHOSEN:
                    hidden = bits >> Int32(p % 64 // 4) & 1 == 0
                if hidden or p > mine or (MANY and p <= mine - window) or (not MANY and p >= end):
                    score[r * WIDE + i] = HIDDEN
                elif AWAY > 0:
                    comptime if AWAY > 0:
                        var distance = mine - p
                        if distance < Int(extent):
                            var more = Float32(0)
                            comptime for j in range(AWAY // 4):
                                var some = table.unsafe_offset(distance * AWAY + 4 * j).unsafe_load[width=4, alignment=16]()
                                more += (asked.slice[4, offset=r * AWAY + 4 * j]() * some).reduce_add()
                            score[r * WIDE + i] += more
                high = max(high, score[r * WIDE + i])
            high = _most(high)
            if lane % 4 == 0:
                top[unsafe_offset=Int(row[r]) * PARTS + part] = high
        barrier()
        comptime for r in range(EIGHTS):
            var most = best[r]
            comptime for w in range(PARTS):
                most = max(most, top[unsafe_offset=Int(row[r]) * PARTS + w])
            var shrink = exp(best[r] - most)
            best[r] = most
            total[r] *= shrink
            comptime for i in range(VALUES):
                acc[r * VALUES + i] *= shrink
            comptime for j in range(SCORES):
                var two = exp(score.slice[2, offset=r * WIDE + 2 * j]() - most).cast[DType.bfloat16]()
                total[r] += two[0].cast[DType.float32]() + two[1].cast[DType.float32]()  # what is really used, so that the weights still add up to one
                var p = part * (SPAN // PARTS) + 8 * j
                weights.unsafe_offset((p // 8 * ROWS + Int(row[r])) * 8 + lane % 4 * 2).unsafe_store[width=2, alignment=4](0, two)
        # 3. The values. The keys are used up since the last barrier.
        if p0 + SPAN < end:
            key = fetch(keys, p0 + SPAN, 0)
        comptime for c in range(HEAD // DIMS):
            comptime if c > 0:
                value = fetch(values, p0, c * DIMS)
                barrier()
            put(value)
            barrier()
            comptime for d in range(SPAN // 16):
                var b = SIMD[DType.bfloat16, 4 * COLUMNS](0)
                comptime for j in range(COLUMNS // 2):
                    b = b.insert[offset=8 * j](ld_matrix[8, transpose=True](ks.unsafe_offset(((part * COLUMNS + 2 * j + lane // 16) * SPAN + 16 * d + lane // 8 % 2 * 8 + lane % 8) * 8).as_imm()))
                comptime for m in range(WARP_ROWS // 16):
                    var a = ld_matrix[8](weights.unsafe_offset(((2 * d + lane // 16) * ROWS + warp_row + 16 * m + lane // 8 % 2 * 8 + lane % 8) * 8).as_imm())
                    comptime for j in range(COLUMNS):
                        _add_product[2 * m * VALUES + (c * COLUMNS + j) * 2, VALUES](acc, a, b.slice[4, offset=4 * j]())

    # 4. The sum of the weights, from all threads of a row, completes the softmax.
    barrier()
    comptime for r in range(EIGHTS):
        var sum = total[r] + warp.shuffle_xor(total[r], UInt32(1))
        sum += warp.shuffle_xor(sum, UInt32(2))
        if lane % 4 == 0:
            top[unsafe_offset=Int(row[r]) * PARTS + part] = sum
    barrier()
    comptime for r in range(EIGHTS):
        if Int(row[r]) < rows:
            var all = Float32(0)
            comptime for w in range(PARTS):
                all += top[unsafe_offset=Int(row[r]) * PARTS + w]
            var token = first + Int(row[r]) // SHARE
            var head = group * SHARE + Int(row[r]) % SHARE
            var piece = pieces.unsafe_offset((number * heads + head) * (HEAD + 2))
            comptime if not MANY:
                if part == 0 and lane % 4 == 0:
                    piece[unsafe_offset=HEAD] = best[r]
                    piece[unsafe_offset=HEAD + 1] = all
            comptime for i in range(VALUES // 2):
                var column = i // COLUMNS * DIMS + part * (DIMS // PARTS) + 8 * (i % COLUMNS) + lane % 4 * 2
                var two = acc.slice[2, offset=r * VALUES + 2 * i]()
                comptime if MANY:
                    y.unsafe_offset((token * heads + head) * HEAD + column).unsafe_store[width=2, alignment=4](0, (two / all).cast[DType.bfloat16]())
                else:
                    piece.unsafe_offset(column).unsafe_store[width=2, alignment=8](0, two)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(JOIN_THREADS)))
@__name(t"attention_join_{HEAD}")
def _join_kernel[
    HEAD: Int, SINKS: Bool
](
    y: MutPointer[BFloat16, MutUntrackedOrigin],
    pieces: ImmPointer[Float32, ImmUntrackedOrigin],
    heads_arg: Int32,
    kv_heads: Int32,
    held: Int32,
    start_at: ImmPointer[Int64, ImmUntrackedOrigin],
    window: Int32,
    sinks: ImmPointer[Float32, ImmUntrackedOrigin],
):
    """One new token: joins what the blocks found for their positions. Each has sums over its own, relative to its highest score."""
    comptime SPAN = _span[HEAD]()
    var heads = Int(heads_arg)
    var i = Int(block_idx.x) * JOIN_THREADS + Int(thread_idx.x)
    var head = i // (HEAD // 2)
    var column = i % (HEAD // 2) * 2
    if head >= heads:
        return
    var positions = Int(start_at[unsafe_offset=0]) + 1
    if window == 0 and positions > Int(held):
        return
    if window > 0:
        positions = min(positions, Int(window))
    var each = _positions_each[SPAN](positions, MOST_BLOCKS // Int(kv_heads))
    var number = (positions + each - 1) // each
    var best = HIDDEN
    var total = Float32(0)
    comptime if SINKS:
        best = sinks[unsafe_offset=head]
        total = 1
    var most = best
    for n in range(number):
        most = max(most, pieces[unsafe_offset=(n * heads + head) * (HEAD + 2) + HEAD])
    total *= exp(best - most)
    var out = SIMD[DType.float32, 2](0)
    for n in range(number):
        var piece = pieces.unsafe_offset((n * heads + head) * (HEAD + 2))
        var share = exp(piece[unsafe_offset=HEAD] - most)
        total += share * piece[unsafe_offset=HEAD + 1]
        out += share * piece.unsafe_offset(column).unsafe_load[width=2, alignment=8]()
    y.unsafe_offset(head * HEAD + column).unsafe_store[width=2, alignment=4](0, (out / total).cast[DType.bfloat16]())
