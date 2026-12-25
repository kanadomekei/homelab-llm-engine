"""Attention over the memory of a conversation, as operations of a MAX graph. How it is computed is in tiles.mojo.

It reads the memory in place and only the positions in use. The standard ops first copy the whole memory, then score every
position and hide the unused ones.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.utils import StaticTuple

from .tiles import JOIN_THREADS, MANY_ROWS, MOST_BLOCKS, _join_kernel, _kernel, _threads


def _attend[
    HEAD: Int, SHARE: Int, SCALED: Bool, SINKS: Bool, CHOSEN: Bool = False
](
    y: Some[Output & Tensor],
    pieces: Some[Output & Tensor],
    q: Some[Input & Tensor],
    kv: Some[MutableInput & Tensor],
    start: Some[Input & Tensor],
    window: UInt32,
    sinks: ImmPointer[Float32, ImmUntrackedOrigin],
    seen: ImmPointer[UInt16, ImmUntrackedOrigin],
    words: Int,
    ctx: DeviceContext,
) raises:
    comptime assert conforms_to(type_of(y), TileTensorable)
    comptime assert conforms_to(type_of(pieces), TileTensorable)
    comptime assert conforms_to(type_of(q), TileTensorable)
    comptime assert conforms_to(type_of(kv), TileTensorable)
    comptime assert conforms_to(type_of(start), TileTensorable)
    comptime KV = type_of(kv).dtype
    comptime assert KV == DType.bfloat16 or KV == DType.float8_e4m3fn, "kv must be bfloat16 or float8_e4m3fn"
    var q_t = q.to_tile_tensor[.bfloat16]()
    var kv_t = kv.to_tile_tensor[KV]()
    var tokens = Int(q_t.dim[0]())
    var heads = Int(q_t.dim[1]())
    var held = Int(kv_t.dim[1]())
    var kv_heads = Int(kv_t.dim[2]())
    if Int(q_t.dim[2]()) != HEAD or Int(kv_t.dim[3]()) != HEAD or heads % kv_heads != 0:
        raise Error("attention: the shapes must be [tokens, heads, HEAD] and [2, positions, kv_heads, HEAD]")
    if tokens > held:
        raise Error("attention: too many positions")

    var y_t = y.to_tile_tensor[.bfloat16]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var pieces_t = pieces.to_tile_tensor[.float32]()
    if heads != kv_heads * SHARE or Int(pieces_t.dim[0]()) != MOST_BLOCKS // kv_heads * heads or Int(pieces_t.dim[1]()) != HEAD + 2:
        raise Error("attention: the working space must be [128 / kv_heads * heads, HEAD + 2], with SHARE heads to a key")
    var at = start.to_tile_tensor[.int64]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()

    def send[MANY: Bool]() raises {imm}:
        ctx.enqueue_function[_kernel[HEAD, SHARE, SCALED, SINKS, CHOSEN, MANY, KV]](
            y_t, pieces_t.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            q_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            kv_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            Int32(tokens), Int32(heads), Int32(kv_heads), Int32(held), at, Int32(Int(window)), sinks, seen, Int32(words),
            grid_dim=(tokens * SHARE + MANY_ROWS - 1) // MANY_ROWS * kv_heads if MANY else MOST_BLOCKS // kv_heads * kv_heads, block_dim=_threads(MANY))

    if tokens > 1:
        send[True]()
    else:
        send[False]()
        ctx.enqueue_function[_join_kernel[HEAD, SINKS]](
            y_t, pieces_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            Int32(heads), Int32(kv_heads), Int32(held), at, Int32(Int(window)), sinks,
            grid_dim=(heads * HEAD // 2 + JOIN_THREADS - 1) // JOIN_THREADS, block_dim=JOIN_THREADS)


@extensibility.register("attention.step")
struct AttentionStep:
    """`q` is [tokens, heads, HEAD], `kv` is [2, positions, kv_heads, HEAD] with the new tokens' keys and values already stored from `start`.

    SHARE neighbouring heads have the same keys and values. SCALED divides the scores by the root of HEAD.
    A token sees the last `window` positions, itself included, or all of them when `window` is 0.
    With a window the memory may be shorter than the conversation: it is used in a circle, so it must hold the window and the new tokens.
    `start` is in GPU memory, so a recorded step (Model.capture) can be replayed at another position. The caller keeps start + tokens within the cache.
    """

    @staticmethod
    def execute[HEAD: Int, SHARE: Int, SCALED: Bool](
        y: Some[Output & Tensor],
        pieces: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[MutableInput & Tensor],
        start: Some[Input & Tensor],
        window: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q), TileTensorable)
        var unused = q.to_tile_tensor[.bfloat16]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]().unsafe_bitcast[Float32]()
        _attend[HEAD, SHARE, SCALED, False](y, pieces, q, kv, start, window, unused, unused.unsafe_bitcast[UInt16](), 0, ctx)


@extensibility.register("attention.step_with_sinks")
struct AttentionStepWithSinks:
    """`attention.step` where each head also has a score for looking at nothing: `sinks` is [heads]."""

    @staticmethod
    def execute[HEAD: Int, SHARE: Int, SCALED: Bool](
        y: Some[Output & Tensor],
        pieces: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[MutableInput & Tensor],
        start: Some[Input & Tensor],
        sinks: Some[Input & Tensor],
        window: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(sinks), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        var s = sinks.to_tile_tensor[.float32]()
        if Int(s.dim[0]()) != Int(q.to_tile_tensor[.bfloat16]().dim[1]()):
            raise Error("attention: one sink for each head")
        _attend[HEAD, SHARE, SCALED, True](y, pieces, q, kv, start, window, s.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), q.to_tile_tensor[.bfloat16]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]().unsafe_bitcast[UInt16](), 0, ctx)


@extensibility.register("attention.step_over_chosen")
struct AttentionStepOverChosen:
    """`attention.step` without a window, where each token sees only the blocks of positions whose bits are set in `seen` (chosen.mojo)."""

    @staticmethod
    def execute[HEAD: Int, SHARE: Int, SCALED: Bool](
        y: Some[Output & Tensor],
        pieces: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[MutableInput & Tensor],
        start: Some[Input & Tensor],
        seen: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(seen), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        var s = seen.to_tile_tensor[.uint16]()
        var unused = q.to_tile_tensor[.bfloat16]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]().unsafe_bitcast[Float32]()
        if Int(s.dim[0]()) != Int(q.to_tile_tensor[.bfloat16]().dim[0]()):
            raise Error("attention: `seen` must have a row for each token")
        _attend[HEAD, SHARE, SCALED, False, True](
            y, pieces, q, kv, start, 0, unused, s.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), Int(s.dim[1]()), ctx)
