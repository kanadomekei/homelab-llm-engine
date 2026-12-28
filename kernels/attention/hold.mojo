"""`attention.hold`: what `attention.turn` is for a model that does not turn by position but holds queries and keys within a length (Inkling)."""

import extensibility
import max.gpu.primitives.warp as warp
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.math import log, sqrt
from std.utils import StaticTuple

from ..pointers import as_imm, as_mut, imm_ptr, mut_ptr

comptime THREADS = 128

# What `limits` holds, in this order.
comptime LONGEST = 0  # a query or key
comptime LONGEST_ASK = 1  # what a query asks of distances
comptime EPSILON = 2  # of the values' norm
comptime FLOOR = 3  # tokens from which on queries grow
comptime GROWTH = 4  # and how fast; 0 if they do not
comptime LIMITS = 5


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS)))
@__name(t"attention_hold_{HEAD}_{KV}")
def _hold_kernel[
    HEAD: Int, AWAY: Int, KV: DType
](
    q: MutPointer[BFloat16, MutUntrackedOrigin],
    asks: MutPointer[Float32, MutUntrackedOrigin],
    kv: MutPointer[Scalar[KV], MutUntrackedOrigin],
    mixed: ImmPointer[BFloat16, ImmUntrackedOrigin],
    keys: ImmPointer[Float32, ImmUntrackedOrigin],
    values: ImmPointer[Float32, ImmUntrackedOrigin],
    weights: ImmPointer[Float32, ImmUntrackedOrigin],
    limits: ImmPointer[Float32, ImmUntrackedOrigin],
    start_at: ImmPointer[Int64, ImmUntrackedOrigin],
    tokens: Int32,
    columns: Int32,
    heads_arg: Int32,
    kv_heads_arg: Int32,
    held_arg: Int32,
    circle: Int32,
):
    """Each warp makes one head of one token: a query and what it asks, a key, or a value. A thread has the numbers lane, lane + 32, ..."""
    comptime EACH = HEAD // 32
    var heads = Int(heads_arg)
    var kv_heads = Int(kv_heads_arg)
    var held = Int(held_arg)
    var work = Int(block_idx.x) * (THREADS // 32) + Int(thread_idx.x) // 32
    var lane = Int(thread_idx.x) % 32
    var parts = heads + 2 * kv_heads
    var token = work // parts
    if token >= Int(tokens):
        return
    var part = work - token * parts
    var place = Int(start_at[unsafe_offset=0]) + token
    if circle == 0 and place >= held:
        return
    var x = SIMD[DType.float32, EACH](0)
    if part < heads:
        var growth = 1 + limits[unsafe_offset=GROWTH] * log(max(Float32(place + 1) / limits[unsafe_offset=FLOOR], 1))
        var row = mixed.unsafe_offset(token * Int(columns))
        comptime for i in range(EACH):
            x[i] = row[unsafe_offset=part * HEAD + lane + 32 * i].cast[DType.float32]() * weights[unsafe_offset=part * (HEAD + AWAY) + lane + 32 * i]
        var most = limits[unsafe_offset=LONGEST]
        x *= growth * most / max(sqrt(warp.sum((x * x).reduce_add())), most)
        comptime for i in range(EACH):
            q[unsafe_offset=(token * heads + part) * HEAD + lane + 32 * i] = x[i].cast[DType.bfloat16]()
        var ask = Float32(0)
        if lane < AWAY:
            ask = row[unsafe_offset=heads * HEAD + part * AWAY + lane].cast[DType.float32]() * weights[unsafe_offset=part * (HEAD + AWAY) + HEAD + lane]
        most = limits[unsafe_offset=LONGEST_ASK]
        ask *= growth * most / max(sqrt(warp.sum(ask * ask)), most)
        if lane < AWAY:
            asks[unsafe_offset=(token * heads + part) * AWAY + lane] = ask
        return
    var is_key = part < heads + kv_heads
    var head = part - heads - (0 if is_key else kv_heads)
    var source = (keys if is_key else values).unsafe_offset((token * kv_heads + head) * HEAD + lane)
    comptime for i in range(EACH):
        x[i] = source[unsafe_offset=32 * i]
    var squares = warp.sum((x * x).reduce_add())
    var most = limits[unsafe_offset=LONGEST]
    x *= most / max(sqrt(squares), most) if is_key else 1 / sqrt(squares / Float32(HEAD) + limits[unsafe_offset=EPSILON])
    var row = place % held if circle != 0 else place
    var to = kv.unsafe_offset((((0 if is_key else held) + row) * kv_heads + head) * HEAD + lane)
    comptime for i in range(EACH):
        to[unsafe_offset=32 * i] = x[i].cast[KV]()


@extensibility.register("attention.hold")
struct AttentionHold:
    """`mixed` [tokens, columns] has each token's queries, then AWAY numbers for each head: what it asks of distances. More may follow.

    `weights` [heads, HEAD + AWAY] multiply both. Then a query is at most LONGEST long, and what it asks LONGEST_ASK, both longer late in a long
    conversation if `limits` say so. `keys` [tokens, kv_heads * HEAD] are held too, `values` get an RMS norm, and both go into `kv` as in `attention.turn`.
    """

    @staticmethod
    def execute[HEAD: Int, AWAY: Int](
        q: Some[Output & Tensor],
        asks: Some[Output & Tensor],
        mixed: Some[Input & Tensor],
        keys: Some[Input & Tensor],
        values: Some[Input & Tensor],
        kv: Some[MutableInput & Tensor],
        weights: Some[Input & Tensor],
        limits: Some[Input & Tensor],
        start: Some[Input & Tensor],
        circle: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(asks), TileTensorable)
        comptime assert conforms_to(type_of(mixed), TileTensorable)
        comptime assert conforms_to(type_of(keys), TileTensorable)
        comptime assert conforms_to(type_of(values), TileTensorable)
        comptime assert conforms_to(type_of(kv), TileTensorable)
        comptime assert conforms_to(type_of(weights), TileTensorable)
        comptime assert conforms_to(type_of(limits), TileTensorable)
        comptime assert conforms_to(type_of(start), TileTensorable)
        comptime KV = type_of(kv).dtype
        comptime assert KV == DType.bfloat16 or KV == DType.float8_e4m3fn, "kv must be bfloat16 or float8_e4m3fn"
        comptime assert HEAD % 32 == 0 and AWAY <= 32, "each of 32 threads takes as many numbers of a head, and at most one of what it asks"
        var q_t = q.to_tile_tensor[.bfloat16]()
        var mixed_t = mixed.to_tile_tensor[.bfloat16]()
        var keys_t = keys.to_tile_tensor[.float32]()
        var values_t = values.to_tile_tensor[.float32]()
        var kv_t = kv.to_tile_tensor[KV]()
        var weights_t = weights.to_tile_tensor[.float32]()
        var limits_t = limits.to_tile_tensor[.float32]()
        var tokens = Int(mixed_t.dim[0]())
        var columns = Int(mixed_t.dim[1]())
        var heads = Int(q_t.dim[1]())
        var kv_heads = Int(kv_t.dim[2]())
        var fits = columns >= heads * (HEAD + AWAY) and Int(keys_t.dim[1]()) == kv_heads * HEAD and Int(values_t.dim[1]()) == kv_heads * HEAD
        fits = fits and Int(kv_t.dim[3]()) == HEAD and Int(weights_t.dim[0]()) == heads and Int(weights_t.dim[1]()) == HEAD + AWAY and Int(limits_t.dim[0]()) == LIMITS
        if not fits:
            raise Error("attention.hold: shapes do not fit")
        ctx.enqueue_function[_hold_kernel[HEAD, AWAY, KV]](
            as_mut(q_t.unsafe_ptr()),
            mut_ptr[.float32](asks),
            as_mut(kv_t.unsafe_ptr()),
            as_imm(mixed_t.unsafe_ptr()),
            as_imm(keys_t.unsafe_ptr()),
            as_imm(values_t.unsafe_ptr()),
            as_imm(weights_t.unsafe_ptr()),
            as_imm(limits_t.unsafe_ptr()),
            imm_ptr[.int64](start),
            Int32(tokens), Int32(columns), Int32(heads), Int32(kv_heads), Int32(Int(kv_t.dim[1]())), Int32(Int(circle)),
            grid_dim=(tokens * (heads + 2 * kv_heads) + THREADS // 32 - 1) // (THREADS // 32), block_dim=THREADS)
