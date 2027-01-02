"""Attention over the memory of a conversation, as operations of a MAX graph. How it is computed is in ../device/nvidia/attention_tile.mojo.

It reads the memory in place and only the positions in use. The standard ops first copy the whole memory, then score every
position and hide the unused ones.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor
from extensibility.workspace import Workspace
from max.gpu.host import DeviceContext

from shared.agreed import SEEN_NUMBER
from ..pointers import as_imm, as_mut, imm_ptr, mut_ptr, size, ws_mut
from ..device import FEW_ROWS, JOIN_THREADS, MANY_ROWS, MOST_BLOCKS, _few_rows, _join_kernel, _kernel, _threads
from .scores import ByDistance, Everything, OverChosen, Scores, WithSinks


def _pieces_bytes[HEAD: Int](q: Some[Tensor], kv: Some[Tensor]) -> Int:
    """Working space for what blocks find that share the positions. Many tokens need none."""
    var few = _few_rows(size[0](q) * (size[1](q) // size[2](kv))) > 0
    return MOST_BLOCKS // size[2](kv) * (size[0](q) if few else 1) * size[1](q) * (HEAD + 2) * 4


def _start[
    S: Scores, KV: DType, //, HEAD: Int, SHARE: Int, SCALED: Bool, ROWS: Int
](
    y: MutPointer[BFloat16, _],
    pieces: MutPointer[Float32, _],
    q: ImmPointer[BFloat16, _],
    kv: ImmPointer[Scalar[KV], _],
    start: ImmPointer[Int64, _],
    tokens: Int,
    heads: Int,
    kv_heads: Int,
    held: Int,
    window: Int,
    scores: S,
    ctx: DeviceContext,
) raises:
    """Starts the kernels, with ROWS queries a block: for the operations, and for tests/engine/test_kernels.mojo."""
    comptime TOKENS = MANY_ROWS // SHARE  # of a block, if there are many
    ctx.enqueue_function[_kernel[S, HEAD, SHARE, SCALED, ROWS, KV]](
        as_mut(y), as_mut(pieces), as_imm(q), as_imm(kv),
        Int32(tokens), Int32(heads), Int32(kv_heads), Int32(held), as_imm(start), Int32(window), scores,
        grid_dim=(tokens + TOKENS - 1) // TOKENS * kv_heads if ROWS == MANY_ROWS else MOST_BLOCKS // kv_heads * kv_heads, block_dim=_threads(ROWS))
    comptime if ROWS < MANY_ROWS:  # blocks shared the positions
        ctx.enqueue_function[_join_kernel[S, HEAD]](
            as_mut(y), as_imm(pieces),
            Int32(tokens), Int32(heads), Int32(kv_heads), Int32(held), as_imm(start), Int32(window), scores,
            grid_dim=(tokens * heads * HEAD // 2 + JOIN_THREADS - 1) // JOIN_THREADS, block_dim=JOIN_THREADS)


def _attend[
    S: Scores, HEAD: Int, SHARE: Int, SCALED: Bool
](
    y: Some[Output & Tensor],
    q: Some[Input & Tensor],
    kv: Some[MutableInput & Tensor],
    start: Some[Input & Tensor],
    ws: Some[Workspace],
    window: UInt32,
    scores: S,
    ctx: DeviceContext,
) raises:
    """What all of these operations do. They differ in what a score depends on."""
    comptime KV = type_of(kv).dtype
    comptime assert KV == DType.bfloat16 or KV == DType.float8_e4m3fn, "kv must be bfloat16 or float8_e4m3fn"
    var tokens = size[0](q)
    var heads = size[1](q)
    var held = size[1](kv)
    var kv_heads = size[2](kv)
    if size[2](q) != HEAD or size[3](kv) != HEAD or heads != kv_heads * SHARE:
        raise Error("attention: the shapes must be [tokens, heads, HEAD] and [2, positions, kv_heads, HEAD]")
    if tokens > held:
        raise Error("attention: too many positions")

    def send[ROWS: Int]() raises {imm}:
        _start[HEAD, SHARE, SCALED, ROWS](
            mut_ptr[.bfloat16](y),
            ws_mut[.float32](ws, _pieces_bytes[HEAD](q, kv)),
            imm_ptr[.bfloat16](q),
            imm_ptr[KV](kv),
            imm_ptr[.int64](start),
            tokens, heads, kv_heads, held, Int(window), scores, ctx)

    var few = _few_rows(tokens * SHARE)
    if not few:
        send[MANY_ROWS]()
    elif few == FEW_ROWS:
        send[FEW_ROWS]()
    else:
        send[16]()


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
        _attend[Everything, HEAD, SHARE, SCALED](y, q, kv, start, ws, window, Everything(), ctx)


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
        if size[0](sinks) != size[1](q):
            raise Error("attention: one sink for each head")
        _attend[WithSinks, HEAD, SHARE, SCALED](y, q, kv, start, ws, window, WithSinks(imm_ptr[.float32](sinks)), ctx)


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
        if size[0](seen) != size[0](q) or size[1](seen) * SEEN_NUMBER < size[1](kv):
            raise Error("attention: `seen` must have a row for each token, and a bit for every block of positions")
        _attend[OverChosen, HEAD, SHARE, SCALED](y, q, kv, start, ws, 0, OverChosen(imm_ptr[.uint16](seen), size[1](seen)), ctx)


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
        comptime assert AWAY > 0 and AWAY % 4 == 0, "the numbers of a distance are read four at a time"
        var tokens = size[0](q)
        var heads = size[1](q)
        if size[0](sinks) != tokens or size[1](sinks) != heads or size[0](asks) != tokens or size[1](asks) != heads or size[2](asks) != AWAY or size[1](table) != AWAY:
            raise Error("attention: each head of each token needs a sink and what it asks of distances")
        var scores = ByDistance[AWAY](imm_ptr[.float32](sinks), imm_ptr[.float32](asks), imm_ptr[.float32](table), size[0](table))
        _attend[ByDistance[AWAY], HEAD, SHARE, SCALED](y, q, kv, start, ws, window, scores, ctx)
