"""`attention.turn`: from the product with the three attention matrices to queries, keys and values that are ready to use.

One pass does what would be a dozen steps with a large array between each two: bias, norm, and the turning by position (RoPE).
"""

import extensibility
import max.gpu.primitives.warp as warp
from extensibility import Input, MutableInput, Output, Tensor
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.math import cos, sin, sqrt
from std.utils import StaticTuple

from ..pointers import as_imm, as_mut, imm_ptr, mut_ptr, size

comptime THREADS = 128


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS)))
@__name(t"attention_turn_{HEAD}_{KV}")
def _turn_kernel[
    HEAD: Int, BIASED: Bool, NORMED: Bool, VALUES: Bool, KV: DType
](
    q: MutPointer[BFloat16, MutUntrackedOrigin],
    kv: MutPointer[Scalar[KV], MutUntrackedOrigin],
    qkv: ImmPointer[BFloat16, ImmUntrackedOrigin],
    extra: ImmPointer[Float32, ImmUntrackedOrigin],
    speed: ImmPointer[Float32, ImmUntrackedOrigin],
    start_at: ImmPointer[Int64, ImmUntrackedOrigin],
    tokens: Int32,
    columns: Int32,
    heads_arg: Int32,
    kv_heads_arg: Int32,
    held_arg: Int32,
    circle: Int32,
):
    """Each warp makes one head of one token. A thread has the pairs lane, lane + 32, ... of the HEAD / 2."""
    comptime PAIRS = HEAD // 64
    comptime HALF = HEAD // 2
    var heads = Int(heads_arg)
    var kv_heads = Int(kv_heads_arg)
    var held = Int(held_arg)
    var parts = Int(columns) // HEAD  # heads in a row: queries, keys, and values unless they are the keys
    var work = Int(block_idx.x) * (THREADS // 32) + Int(thread_idx.x) // 32
    var lane = Int(thread_idx.x) % 32
    var token = work // parts
    if token >= Int(tokens):
        return
    var part = work - token * parts
    var place = Int(start_at[unsafe_offset=0]) + token
    if circle == 0 and place >= held:
        return
    var row = place % held if circle != 0 else place

    var a = SIMD[DType.float32, PAIRS](0)
    var b = SIMD[DType.float32, PAIRS](0)
    var at = token * Int(columns) + part * HEAD + lane
    comptime for p in range(PAIRS):
        a[p] = qkv[unsafe_offset=at + 32 * p].cast[DType.float32]()
        b[p] = qkv[unsafe_offset=at + 32 * p + HALF].cast[DType.float32]()
        comptime if BIASED:
            a[p] += extra[unsafe_offset=part * HEAD + lane + 32 * p]
            b[p] += extra[unsafe_offset=part * HEAD + lane + 32 * p + HALF]
    comptime if NORMED:  # `extra` is the queries' and the keys' weights, then the number that keeps the root from being 0
        var most = warp.sum((a * a + b * b).reduce_add())
        var by = 1 / sqrt(most / Float32(HEAD) + extra[unsafe_offset=2 * HEAD])
        if VALUES or part < heads + kv_heads:
            a *= by
            b *= by

    var is_query = part < heads
    var is_key = not is_query and part < heads + kv_heads
    var value = (1 * held + row) * kv_heads * HEAD + lane  # where this token's values begin
    if not is_query:
        var head = part - heads if is_key else part - heads - kv_heads
        if not is_key or parts == heads + kv_heads:
            comptime for p in range(PAIRS):
                kv[unsafe_offset=value + head * HEAD + 32 * p] = a[p].cast[KV]()
                kv[unsafe_offset=value + head * HEAD + 32 * p + HALF] = b[p].cast[KV]()
        if not is_key:
            return
    var size = speed[unsafe_offset=HALF]
    var to_q = q.unsafe_offset((token * heads + part) * HEAD)
    var to_k = kv.unsafe_offset((row * kv_heads + part - heads) * HEAD)
    comptime for p in range(PAIRS):
        var i = lane + 32 * p
        comptime if NORMED:
            var weights = extra.unsafe_offset(0 if is_query else HEAD)
            a[p] *= weights[unsafe_offset=i]
            b[p] *= weights[unsafe_offset=i + HALF]
        var angle = Float32(place) * speed[unsafe_offset=i]
        var c = cos(angle)
        var s = sin(angle)
        var x0 = size * (a[p] * c - b[p] * s)
        var x1 = size * (b[p] * c + a[p] * s)
        if is_query:
            to_q[unsafe_offset=i] = x0.cast[DType.bfloat16]()
            to_q[unsafe_offset=i + HALF] = x1.cast[DType.bfloat16]()
        else:
            to_k[unsafe_offset=i] = x0.cast[KV]()
            to_k[unsafe_offset=i + HALF] = x1.cast[KV]()


def _turn[
    KV: DType, //, HEAD: Int, BIASED: Bool, NORMED: Bool, VALUES: Bool
](
    q: MutPointer[BFloat16, _],
    kv: MutPointer[Scalar[KV], _],
    qkv: ImmPointer[BFloat16, _],
    extra: ImmPointer[Float32, _],
    speed: ImmPointer[Float32, _],
    start: ImmPointer[Int64, _],
    tokens: Int,
    columns: Int,
    heads: Int,
    kv_heads: Int,
    held: Int,
    circle: Bool,
    ctx: DeviceContext,
) raises:
    """Starts the kernel: for the operation, and for tests/engine/test_kernels.mojo."""
    comptime WARPS = THREADS // 32
    ctx.enqueue_function[_turn_kernel[HEAD, BIASED, NORMED, VALUES, KV]](
        as_mut(q),
        as_mut(kv),
        as_imm(qkv),
        as_imm(extra),
        as_imm(speed),
        as_imm(start),
        Int32(tokens), Int32(columns), Int32(heads), Int32(kv_heads), Int32(held), Int32(Int(circle)),
        grid_dim=(tokens * (columns // HEAD) + WARPS - 1) // WARPS, block_dim=THREADS)


@extensibility.register("attention.turn")
struct AttentionTurn:
    """`qkv` [tokens, columns] holds each token's heads one after the other: queries, keys, values. Without values, they are the keys before their norm.

    Gives the queries, and puts the keys and values into `kv` [2, positions, kv_heads, HEAD] from position `start`. With `circle` the positions go round.
    `speed` [HEAD / 2 + 1]: how far each pair (i, i + HEAD / 2) turns from one position to the next, then what all are multiplied by.
    With BIASED, `extra` [columns] is added first. With NORMED, every head is brought to length one a number (the values only with VALUES),
    and `extra` [2 * HEAD + 1] holds the weights for queries and keys, and what is added under the root.
    """

    @staticmethod
    def execute[HEAD: Int, BIASED: Bool, NORMED: Bool, VALUES: Bool](
        q: Some[Output & Tensor],
        qkv: Some[Input & Tensor],
        kv: Some[MutableInput & Tensor],
        extra: Some[Input & Tensor],
        speed: Some[Input & Tensor],
        start: Some[Input & Tensor],
        circle: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime KV = type_of(kv).dtype
        comptime assert KV == DType.bfloat16 or KV == DType.float8_e4m3fn, "kv must be bfloat16 or float8_e4m3fn"
        comptime assert HEAD % 64 == 0, "each of 32 threads takes whole pairs"
        var tokens = size[0](qkv)
        var columns = size[1](qkv)
        var heads = size[1](q)
        var kv_heads = size[2](kv)
        var values = columns // HEAD - heads - kv_heads
        var fits = columns % HEAD == 0 and (values == 0 or values == kv_heads) and size[3](kv) == HEAD and size[0](speed) == HEAD // 2 + 1
        comptime if BIASED:
            fits = fits and size[0](extra) == columns
        comptime if NORMED:
            fits = fits and size[0](extra) == 2 * HEAD + 1
        if not fits:
            raise Error("attention.turn: shapes do not fit")
        _turn[HEAD, BIASED, NORMED, VALUES](
            mut_ptr[.bfloat16](q),
            mut_ptr[KV](kv),
            imm_ptr[.bfloat16](qkv),
            imm_ptr[.float32](extra),
            imm_ptr[.float32](speed),
            imm_ptr[.int64](start),
            tokens, columns, heads, kv_heads, size[1](kv), circle != 0, ctx)
