"""Attention over the memory of a conversation, as operations of a MAX graph. How it is computed is in attention_tiles.mojo.

It reads the memory in place and only the positions in use. The standard ops first copy the whole memory, then score every
position and hide the unused ones.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.utils import StaticTuple

from .attention_tiles import JOIN_THREADS, MANY_ROWS, MOST_BLOCKS, _join_kernel, _kernel, _threads


def _attend[
    HEAD: Int, SHARE: Int, SCALED: Bool, SINKS: Bool
](
    y: Some[Output & Tensor],
    pieces: Some[Output & Tensor],
    q: Some[Input & Tensor],
    kv: Some[MutableInput & Tensor],
    start: Some[Input & Tensor],
    window: UInt32,
    sinks: ImmPointer[Float32, ImmUntrackedOrigin],
    ctx: DeviceContext,
) raises:
    comptime assert conforms_to(type_of(y), TileTensorable)
    comptime assert conforms_to(type_of(pieces), TileTensorable)
    comptime assert conforms_to(type_of(q), TileTensorable)
    comptime assert conforms_to(type_of(kv), TileTensorable)
    comptime assert conforms_to(type_of(start), TileTensorable)
    var q_t = q.to_tile_tensor[.bfloat16]()
    var kv_t = kv.to_tile_tensor[.bfloat16]()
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
        ctx.enqueue_function[_kernel[HEAD, SHARE, SCALED, SINKS, MANY]](
            y_t, pieces_t.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            q_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            kv_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            Int32(tokens), Int32(heads), Int32(kv_heads), Int32(held), at, Int32(Int(window)), sinks,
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
        _attend[HEAD, SHARE, SCALED, False](y, pieces, q, kv, start, window, unused, ctx)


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
        _attend[HEAD, SHARE, SCALED, True](y, pieces, q, kv, start, window, s.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), ctx)


comptime STORE_THREADS = 256


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(STORE_THREADS)))
@__name("attention_store")
def _store_kernel(
    kv: MutPointer[BFloat16, MutUntrackedOrigin],
    k: ImmPointer[BFloat16, ImmUntrackedOrigin],
    v: ImmPointer[BFloat16, ImmUntrackedOrigin],
    start_at: ImmPointer[Int64, ImmUntrackedOrigin],
    tokens: Int32,
    row_arg: Int32,
    held_arg: Int32,
    circle: Int32,
):
    var row = Int(row_arg)
    var held = Int(held_arg)
    var start = Int(start_at[unsafe_offset=0])
    if circle == 0 and start + Int(tokens) > held:
        return
    var i = 8 * (Int(block_idx.x) * STORE_THREADS + Int(thread_idx.x))
    if i < Int(tokens) * row:
        var to = kv.unsafe_offset((start + i // row) % held * row + i % row)
        to.unsafe_store[width=8, alignment=16](0, k.unsafe_offset(i).unsafe_load[width=8, alignment=16]())
        to.unsafe_offset(held * row).unsafe_store[width=8, alignment=16](0, v.unsafe_offset(i).unsafe_load[width=8, alignment=16]())


@extensibility.register("attention.store")
struct AttentionStore:
    """Writes the new tokens' keys and values ([tokens, kv_heads, HEAD] each) into `kv` ([2, positions, kv_heads, HEAD]) from position `start`, read on the GPU.

    With `circle`, the positions go round: p is at p modulo the memory's length. Otherwise nothing is written past its end.
    """

    @staticmethod
    def execute(
        kv: Some[MutableInput & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        start: Some[Input & Tensor],
        circle: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(kv), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(v), TileTensorable)
        comptime assert conforms_to(type_of(start), TileTensorable)
        var kv_t = kv.to_tile_tensor[.bfloat16]()
        var k_t = k.to_tile_tensor[.bfloat16]()
        var tokens = Int(k_t.dim[0]())
        var row = Int(k_t.dim[1]()) * Int(k_t.dim[2]())
        if row != Int(kv_t.dim[2]()) * Int(kv_t.dim[3]()) or row % 8 != 0:
            raise Error("attention: the keys do not fit the memory")
        ctx.enqueue_function[_store_kernel](
            kv_t.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            k_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            v.to_tile_tensor[.bfloat16]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            start.to_tile_tensor[.int64]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            Int32(tokens), Int32(row), Int32(Int(kv_t.dim[1]())), Int32(Int(circle)),
            grid_dim=(tokens * row // 8 + STORE_THREADS - 1) // STORE_THREADS, block_dim=STORE_THREADS)
