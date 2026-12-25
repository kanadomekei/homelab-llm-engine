"""`attention.choose`: which earlier tokens a new one looks at, when only some of a long conversation are read (Qwen4's sparse attention).

Every BLOCK tokens of the conversation have one short key together: the mean of theirs. A new token compares its own short queries with
these keys, and its attention then sees only the best blocks, and the tokens after the last whole block. Up to `budget` blocks it sees
everything, so short conversations lose nothing.

The memory has every token's own short key (they are needed until their block is whole, and again after going back in a conversation),
and each block's key where its last token is. So whatever keeps or returns a range of positions needs to know nothing about blocks.
"""

import extensibility
import max.gpu.primitives.warp as warp
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.sync import barrier
from std.math import cos, sin, sqrt
from std.memory import bitcast, unsafe_stack_allocation
from std.utils import StaticTuple

comptime D = 128  # numbers in a short key or query
comptime HEADS = 4  # queries of a token
comptime TURNED = 64  # the first so many numbers of each turn with the position, as pairs (i, i + 32)
comptime BLOCK = 4  # tokens with one key
comptime IN = (HEADS + 1) * D  # a token's queries, then its key
comptime EXTRA = 2 * D + 1  # weights of the queries' and of the keys' norm, and its epsilon
comptime BITS = 16  # blocks in one number of the answer
comptime THREADS = 128
comptime PICKERS = 256
comptime MOST = 8192  # blocks whose scores fit in the shared memory of the GPU's blocks
comptime ORDER = 13  # bits of a block's number


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS)))
@__name("attention_short_keys")
def _keys_kernel(
    asked: MutPointer[Float32, MutUntrackedOrigin],
    memory: MutPointer[BFloat16, MutUntrackedOrigin],
    x: ImmPointer[BFloat16, ImmUntrackedOrigin],
    extra: ImmPointer[Float32, ImmUntrackedOrigin],
    speed: ImmPointer[Float32, ImmUntrackedOrigin],
    start_at: ImmPointer[Int64, ImmUntrackedOrigin],
    tokens: Int32,
    held: Int32,
):
    """Each warp makes one query of one token, or keeps its key and, after the last token of a block, makes the block's."""
    var work = Int(block_idx.x) * (THREADS // 32) + Int(thread_idx.x) // 32
    var lane = Int(thread_idx.x) % 32
    var token = work // (HEADS + 1)
    if token >= Int(tokens):
        return
    var part = work % (HEADS + 1)
    var is_key = part == HEADS
    var place = Int(start_at[unsafe_offset=0]) + token
    if place >= Int(held):
        return
    var a = SIMD[DType.float32, 4](0)  # numbers lane, lane + 32, ...
    comptime for i in range(4):
        a[i] = x[unsafe_offset=token * IN + part * D + lane + 32 * i].cast[DType.float32]()
    if is_key:
        comptime for i in range(4):
            memory[unsafe_offset=place * D + lane + 32 * i] = a[i].cast[DType.bfloat16]()
        if place % BLOCK != BLOCK - 1:
            return
        comptime for back in range(1, BLOCK):
            comptime for i in range(4):
                var at = lane + 32 * i
                if token >= back:
                    a[i] += x[unsafe_offset=(token - back) * IN + HEADS * D + at].cast[DType.float32]()
                else:
                    a[i] += memory[unsafe_offset=(place - back) * D + at].cast[DType.float32]()
        a /= BLOCK
        place -= BLOCK - 1  # a block turns like its first token
    a *= 1 / sqrt(warp.sum((a * a).reduce_add()) / D + extra[unsafe_offset=EXTRA - 1])
    comptime for i in range(4):
        a[i] *= extra[unsafe_offset=(D if is_key else 0) + lane + 32 * i]
    var angle = Float32(place) * speed[unsafe_offset=lane]
    var c = cos(angle)
    var s = sin(angle)
    var out = SIMD[DType.float32, 4](a[0] * c - a[1] * s, a[1] * c + a[0] * s, a[2], a[3])
    comptime for i in range(4):
        if is_key:
            memory[unsafe_offset=(Int(held) + place + BLOCK - 1) * D + lane + 32 * i] = out[i].cast[DType.bfloat16]()
        else:
            asked[unsafe_offset=(token * HEADS + part) * D + lane + 32 * i] = out[i]


@always_inline
def _rank(score: Float32, block: Int) -> UInt64:
    """Orders blocks by score, and those with the same one by age: no two have the same rank."""
    return bitcast[DType.uint32](score).cast[DType.uint64]() << ORDER | UInt64(MOST - 1 - block)


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(PICKERS)))
@__name("attention_choose")
def _choose_kernel(
    seen: MutPointer[UInt16, MutUntrackedOrigin],
    asked: ImmPointer[Float32, ImmUntrackedOrigin],
    memory: ImmPointer[BFloat16, ImmUntrackedOrigin],
    start_at: ImmPointer[Int64, ImmUntrackedOrigin],
    held: Int32,
    words: Int32,
    budget: Int32,
):
    """Block t chooses for token t. The lowest rank that is still good enough is found bit by bit, from the highest on."""
    var token = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var blocks = (Int(start_at[unsafe_offset=0]) + token + 1) // BLOCK  # the whole ones
    var to = seen.unsafe_offset(token * Int(words))
    if blocks <= Int(budget) or blocks > MOST:
        for w in range(tid, Int(words), PICKERS):
            to[unsafe_offset=w] = 65535
        return
    var scores = unsafe_stack_allocation[MOST, Float32, address_space=.shared]()
    var counts = unsafe_stack_allocation[PICKERS // 32, Int32, address_space=.shared]()
    var query = unsafe_stack_allocation[HEADS * D, Float32, address_space=.shared, alignment=16]()
    comptime for i in range(HEADS * D // PICKERS):
        query[unsafe_offset=tid + PICKERS * i] = asked[unsafe_offset=token * HEADS * D + tid + PICKERS * i]
    barrier()
    var keys = memory.unsafe_offset((Int(held) + BLOCK - 1) * D)
    for b in range(tid, blocks, PICKERS):
        var key = keys.unsafe_offset(b * BLOCK * D)
        var products = SIMD[DType.float32, HEADS](0)
        comptime for i in range(D // 8):
            var some = key.unsafe_offset(8 * i).unsafe_load[width=8, alignment=16]().cast[DType.float32]()
            comptime for h in range(HEADS):
                comptime for j in range(2):
                    var q = query.unsafe_offset(h * D + 8 * i + 4 * j).unsafe_load[width=4, alignment=16]()
                    products[h] += (some.slice[4, offset=4 * j]() * q).reduce_add()
        scores[unsafe_offset=b] = max(products, SIMD[DType.float32, HEADS](0)).reduce_add()
    var least = UInt64(0)
    for bit in range(31 + ORDER - 1, -1, -1):
        var higher = least | UInt64(1) << UInt64(bit)
        var mine = Int32(0)
        for b in range(tid, blocks, PICKERS):
            if _rank(scores[unsafe_offset=b], b) >= higher:
                mine += 1
        mine = warp.sum(mine)
        barrier()
        if tid % 32 == 0:
            counts[unsafe_offset=tid // 32] = mine
        barrier()
        var all = Int32(0)
        comptime for w in range(PICKERS // 32):
            all += counts[unsafe_offset=w]
        if all >= budget:
            least = higher
    for w in range(tid, Int(words), PICKERS):
        var bits = UInt16(0)
        comptime for i in range(BITS):
            var b = w * BITS + i
            if b >= blocks or _rank(scores[unsafe_offset=b], b) >= least:  # those that are not whole are always seen
                bits |= UInt16(1) << UInt16(i)
        to[unsafe_offset=w] = bits


@extensibility.register("attention.choose")
struct AttentionChoose:
    """`x` [tokens, IN] is the product with the layer's matrix for short queries and keys; `memory` [2, positions, 1, D] the conversation's.

    `seen` [tokens, positions / 64 rounded up]: a bit for every block of BLOCK positions, for `attention.step_over_chosen`.
    `extra` [EXTRA]; `speed` [TURNED / 2]: how far each pair turns from one position to the next. `asked` is working space.
    """

    @staticmethod
    def execute(
        seen: Some[Output & Tensor],
        asked: Some[Output & Tensor],
        x: Some[Input & Tensor],
        memory: Some[MutableInput & Tensor],
        extra: Some[Input & Tensor],
        speed: Some[Input & Tensor],
        start: Some[Input & Tensor],
        budget: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(seen), TileTensorable)
        comptime assert conforms_to(type_of(asked), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(memory), TileTensorable)
        comptime assert conforms_to(type_of(extra), TileTensorable)
        comptime assert conforms_to(type_of(speed), TileTensorable)
        comptime assert conforms_to(type_of(start), TileTensorable)
        var seen_t = seen.to_tile_tensor[.uint16]()
        var asked_t = asked.to_tile_tensor[.float32]()
        var x_t = x.to_tile_tensor[.bfloat16]()
        var memory_t = memory.to_tile_tensor[.bfloat16]()
        var extra_t = extra.to_tile_tensor[.float32]()
        var speed_t = speed.to_tile_tensor[.float32]()
        var tokens = Int(x_t.dim[0]())
        var held = Int(memory_t.dim[1]())
        var words = Int(seen_t.dim[1]())
        var fits = Int(x_t.dim[1]()) == IN and Int(asked_t.dim[1]()) == HEADS * D and Int(memory_t.dim[2]()) == 1 and Int(memory_t.dim[3]()) == D
        fits = fits and Int(extra_t.dim[0]()) == EXTRA and Int(speed_t.dim[0]()) == TURNED // 2 and words * BITS * BLOCK >= held
        if not fits:
            raise Error("attention.choose: shapes do not fit")
        if held > MOST * BLOCK:
            raise Error("this model's conversations can have up to ", MOST * BLOCK, " tokens here")
        var asked_p = asked_t.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var memory_p = memory_t.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var start_p = start.to_tile_tensor[.int64]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
        ctx.enqueue_function[_keys_kernel](
            asked_p, memory_p, x_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            extra_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](), speed_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            start_p, Int32(tokens), Int32(held),
            grid_dim=(tokens * (HEADS + 1) + THREADS // 32 - 1) // (THREADS // 32), block_dim=THREADS)
        ctx.enqueue_function[_choose_kernel](
            seen_t.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), asked_p.as_imm(), memory_p.as_imm(), start_p,
            Int32(held), Int32(words), Int32(Int(budget)), grid_dim=tokens, block_dim=PICKERS)
