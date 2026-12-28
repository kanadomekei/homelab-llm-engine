"""Attention over the memory of a conversation, as operations of a MAX graph. How it is computed is in ../nvidia/attention_tile.mojo.

It reads the memory in place and only the positions in use. The standard ops first copy the whole memory, then score every
position and hide the unused ones.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from extensibility.workspace import Workspace
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.utils import StaticTuple

from ..pointers import as_imm, imm_ptr, mut_ptr, ws_mut
from ..device import JOIN_THREADS, MANY_ROWS, MOST_BLOCKS, _join_kernel, _kernel, _threads


def _pieces_bytes[HEAD: Int](q: Some[Tensor], kv: Some[Tensor]) -> Int:
    """Scratch bytes for split-KV attention partials."""
    var heads = Int(q.shape()[1].value())
    var kv_heads = Int(kv.shape()[2].value())
    return MOST_BLOCKS // kv_heads * heads * (HEAD + 2) * 4


def _attend[
    HEAD: Int, SHARE: Int, SCALED: Bool, SINKS: Bool, CHOSEN: Bool = False, AWAY: Int = 0
](
    y: Some[Output & Tensor],
    q: Some[Input & Tensor],
    kv: Some[MutableInput & Tensor],
    start: Some[Input & Tensor],
    ws: Some[Workspace],
    window: UInt32,
    sinks: ImmPointer[Float32, ImmUntrackedOrigin],
    seen: ImmPointer[UInt16, ImmUntrackedOrigin],
    words: Int,
    ctx: DeviceContext,
    asks: Optional[ImmPointer[Float32, ImmUntrackedOrigin]] = None,
    table: Optional[ImmPointer[Float32, ImmUntrackedOrigin]] = None,
    extent: Int = 0,
) raises:
    comptime assert conforms_to(type_of(y), TileTensorable)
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
    if Int(q_t.dim[2]()) != HEAD or Int(kv_t.dim[3]()) != HEAD or heads % kv_heads != 0 or heads != kv_heads * SHARE:
        raise Error("attention: the shapes must be [tokens, heads, HEAD] and [2, positions, kv_heads, HEAD]")
    if tokens > held:
        raise Error("attention: too many positions")

    var y_t = mut_ptr[.bfloat16](y)
    var pieces_p = ws_mut[.float32](ws, MOST_BLOCKS // kv_heads * heads * (HEAD + 2) * 4)
    var at = imm_ptr[.int64](start)

    def send[MANY: Bool]() raises {imm}:
        ctx.enqueue_function[_kernel[HEAD, SHARE, SCALED, SINKS, CHOSEN, MANY, KV, AWAY]](
            y_t, pieces_p,
            as_imm(q_t.unsafe_ptr()),
            as_imm(kv_t.unsafe_ptr()),
            Int32(tokens), Int32(heads), Int32(kv_heads), Int32(held), at, Int32(Int(window)), sinks, seen, Int32(words),
            asks.or_else(sinks), table.or_else(sinks), Int32(extent),
            grid_dim=(tokens + MANY_ROWS // SHARE - 1) // (MANY_ROWS // SHARE) * kv_heads if MANY else MOST_BLOCKS // kv_heads * kv_heads, block_dim=_threads(MANY))

    if tokens > 1:
        send[True]()
    else:
        send[False]()
        ctx.enqueue_function[_join_kernel[HEAD, SINKS]](
            y_t, pieces_p.as_imm(),
            Int32(heads), Int32(kv_heads), Int32(held), at, Int32(Int(window)), sinks,
            grid_dim=(heads * HEAD // 2 + JOIN_THREADS - 1) // JOIN_THREADS, block_dim=JOIN_THREADS)


@extensibility.register("attention.step")
struct AttentionStep:
    """`q` is [tokens, heads, HEAD], `kv` is [2, positions, kv_heads, HEAD] with the new tokens' keys and values already stored from `start`.

    SHARE neighbouring heads have the same keys and values. SCALED divides the scores by the root of HEAD.
    A token sees the last `window` positions, itself included, or all of them when `window` is 0.
    With a window the memory may be shorter than the conversation: it is used in a circle, so it must hold the window and the new tokens.
    `start` is in GPU memory, so a recorded step can be replayed at another position. The caller keeps start + tokens within the cache.
    """

    @staticmethod
    def workspace_size[HEAD: Int, SHARE: Int, SCALED: Bool](
        q: Some[Tensor],
        kv: Some[Tensor],
        start: Some[Tensor],
    ) -> Int:
        return _pieces_bytes[HEAD](q, kv)

    @staticmethod
    def execute[HEAD: Int, SHARE: Int, SCALED: Bool](
        y: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[MutableInput & Tensor],
        start: Some[Input & Tensor],
        window: UInt32,
        ws: Some[Workspace],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q), TileTensorable)
        var unused = imm_ptr[.bfloat16](q).unsafe_bitcast[Float32]()
        _attend[HEAD, SHARE, SCALED, False](y, q, kv, start, ws, window, unused, unused.unsafe_bitcast[UInt16](), 0, ctx)


@extensibility.register("attention.step_with_sinks")
struct AttentionStepWithSinks:
    """`attention.step` where each head also has a score for looking at nothing: `sinks` is [heads]."""

    @staticmethod
    def workspace_size[HEAD: Int, SHARE: Int, SCALED: Bool](
        q: Some[Tensor],
        kv: Some[Tensor],
        start: Some[Tensor],
        sinks: Some[Tensor],
    ) -> Int:
        return _pieces_bytes[HEAD](q, kv)

    @staticmethod
    def execute[HEAD: Int, SHARE: Int, SCALED: Bool](
        y: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[MutableInput & Tensor],
        start: Some[Input & Tensor],
        sinks: Some[Input & Tensor],
        window: UInt32,
        ws: Some[Workspace],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(sinks), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        var s = sinks.to_tile_tensor[.float32]()
        if Int(s.dim[0]()) != Int(q.to_tile_tensor[.bfloat16]().dim[1]()):
            raise Error("attention: one sink for each head")
        _attend[HEAD, SHARE, SCALED, True](y, q, kv, start, ws, window, as_imm(s.unsafe_ptr()), imm_ptr[.bfloat16](q).unsafe_bitcast[UInt16](), 0, ctx)


@extensibility.register("attention.step_over_chosen")
struct AttentionStepOverChosen:
    """`attention.step` without a window, where each token sees only the blocks of positions whose bits are set in `seen` (chosen.mojo)."""

    @staticmethod
    def workspace_size[HEAD: Int, SHARE: Int, SCALED: Bool](
        q: Some[Tensor],
        kv: Some[Tensor],
        start: Some[Tensor],
        seen: Some[Tensor],
    ) -> Int:
        return _pieces_bytes[HEAD](q, kv)

    @staticmethod
    def execute[HEAD: Int, SHARE: Int, SCALED: Bool](
        y: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[MutableInput & Tensor],
        start: Some[Input & Tensor],
        seen: Some[Input & Tensor],
        ws: Some[Workspace],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(seen), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        var s = seen.to_tile_tensor[.uint16]()
        var unused = imm_ptr[.bfloat16](q).unsafe_bitcast[Float32]()
        if Int(s.dim[0]()) != Int(q.to_tile_tensor[.bfloat16]().dim[0]()):
            raise Error("attention: `seen` must have a row for each token")
        _attend[HEAD, SHARE, SCALED, False, True](
            y, q, kv, start, ws, 0, unused, as_imm(s.unsafe_ptr()), Int(s.dim[1]()), ctx)


@extensibility.register("attention.step_by_distance")
struct AttentionStepByDistance:
    """`attention.step` where a score also depends on how far away a position is, and how much on what the token asks.

    `asks` [tokens, heads, AWAY] times `table` [distances, AWAY] is added to the scores; nothing is where the table ends.
    `sinks` [tokens, heads] are scores for looking at nothing.
    """

    @staticmethod
    def workspace_size[HEAD: Int, SHARE: Int, SCALED: Bool, AWAY: Int](
        q: Some[Tensor],
        kv: Some[Tensor],
        start: Some[Tensor],
        sinks: Some[Tensor],
        asks: Some[Tensor],
        table: Some[Tensor],
    ) -> Int:
        return _pieces_bytes[HEAD](q, kv)

    @staticmethod
    def execute[HEAD: Int, SHARE: Int, SCALED: Bool, AWAY: Int](
        y: Some[Output & Tensor],
        q: Some[Input & Tensor],
        kv: Some[MutableInput & Tensor],
        start: Some[Input & Tensor],
        sinks: Some[Input & Tensor],
        asks: Some[Input & Tensor],
        table: Some[Input & Tensor],
        window: UInt32,
        ws: Some[Workspace],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(sinks), TileTensorable)
        comptime assert conforms_to(type_of(asks), TileTensorable)
        comptime assert conforms_to(type_of(table), TileTensorable)
        comptime assert AWAY > 0 and AWAY % 4 == 0, "the numbers of a distance are read four at a time"
        var q_t = q.to_tile_tensor[.bfloat16]()
        var s = sinks.to_tile_tensor[.float32]()
        var a = asks.to_tile_tensor[.float32]()
        var t = table.to_tile_tensor[.float32]()
        var tokens = Int(q_t.dim[0]())
        var heads = Int(q_t.dim[1]())
        if Int(s.dim[0]()) != tokens or Int(s.dim[1]()) != heads or Int(a.dim[0]()) != tokens or Int(a.dim[1]()) != heads or Int(a.dim[2]()) != AWAY or Int(t.dim[1]()) != AWAY:
            raise Error("attention: each head of each token needs a sink and what it asks of distances")
        _attend[HEAD, SHARE, SCALED, True, AWAY=AWAY](y, q, kv, start, ws, window, as_imm(s.unsafe_ptr()), imm_ptr[.bfloat16](q).unsafe_bitcast[UInt16](), 0, ctx, as_imm(a.unsafe_ptr()), as_imm(t.unsafe_ptr()), Int(t.dim[0]()))
