"""`mixing.states`: what a part of a layer begins with, where layers ask for a mixture of earlier states instead of adding to one (Inkling).

One launch does what would otherwise be some twenty small operations, each with a buffer of its own that MAX keeps for too long. Only with a
bank, and for up to FEW tokens, there are four: the matrices are then too much for one block, so many blocks share them.
"""

import extensibility
import max.gpu.primitives.warp as warp
from extensibility import Input, Output, Tensor, TileTensorable
from extensibility.workspace import Workspace
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.sync import barrier
from std.math import exp, sqrt, tanh
from std.memory import unsafe_stack_allocation
from std.utils import StaticTuple

from ..pointers import as_imm, imm_ptr, mut_ptr, ws_mut

comptime THREADS = 256
comptime WARPS = THREADS // 32
comptime STATES = 16  # sums for each token at first: the scores, and the size of x
comptime FEW = 8  # tokens
comptime EPSILON = 1e-6  # of the norms without weights


@always_inline
def _begun_size[DIM: Int, RANK: Int]() -> Int:
    """Numbers that `begun` has for each token."""
    return 2 * DIM + 2 + RANK


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS)))
@__name(t"mixing_states_{Y}_{DIM}_{RANK}_{TOKENS}_{CONTROLLED}_{BEGIN}")
def _states_kernel[
    Y: DType, DIM: Int, RANK: Int, TOKENS: Int, CONTROLLED: Bool, BEGIN: Bool
](
    y: MutPointer[Scalar[Y], MutUntrackedOrigin],
    all_begun: MutPointer[Float32, MutUntrackedOrigin],
    x: ImmPointer[Float32, ImmUntrackedOrigin],
    states: ImmPointer[Float32, ImmUntrackedOrigin],
    asked: ImmPointer[Float32, ImmUntrackedOrigin],
    norm: ImmPointer[Float32, ImmUntrackedOrigin],
    bank: ImmPointer[Float32, ImmUntrackedOrigin],
    asked_bank: ImmPointer[Float32, ImmUntrackedOrigin],
    down: ImmPointer[Float32, ImmUntrackedOrigin],
    gain: ImmPointer[Float32, ImmUntrackedOrigin],
    forget: ImmPointer[Float32, ImmUntrackedOrigin],
    tokens: Int32,
    states_arg: Int32,
    bank_arg: Int32,
    with_x: Int32,
    epsilon: Float32,
):
    """A block makes TOKENS tokens, so that these share what is read of the matrices. A thread has the numbers t, t + THREADS, ...

    BEGIN: only the mixture and the message, into `begun` (see `_down_kernel`).
    """
    comptime EACH = DIM // THREADS
    comptime SUMS = max(TOKENS * RANK, TOKENS * STATES)
    var t = Int(thread_idx.x)
    var first = Int(block_idx.x) * TOKENS
    var here = min(Int(tokens) - first, TOKENS)
    var count = Int(states_arg)
    var banked = Int(bank_arg)
    var parts = unsafe_stack_allocation[WARPS * SUMS, Float32, address_space=.shared]()
    var sums = unsafe_stack_allocation[SUMS, Float32, address_space=.shared]()
    var mine = unsafe_stack_allocation[TOKENS * EACH, Float32]()
    var message = unsafe_stack_allocation[TOKENS * EACH, Float32]()

    @always_inline
    def add(at: Int, value: Float32) {imm}:
        var of_warp = warp.sum(value)
        if t % 32 == 0:
            parts[unsafe_offset=t // 32 * SUMS + at] = of_warp

    @always_inline
    def add_up(n: Int) {imm}:
        """`sums` has the first n sums over all threads."""
        barrier()
        for at in range(t, n, THREADS):
            var sum = Float32(0)
            comptime for w in range(WARPS):
                sum += parts[unsafe_offset=w * SUMS + at]
            sums[unsafe_offset=at] = sum
        barrier()

    # 1. How much every state is like what is asked for
    comptime for s in range(TOKENS):
        if s < here:
            var at = s * STATES
            for k in range(count):
                var row = states.unsafe_offset(((first + s) * count + k) * DIM + t)
                var dot = Float32(0)
                comptime for i in range(EACH):
                    dot += row[unsafe_offset=i * THREADS] * asked[unsafe_offset=i * THREADS + t]
                add(at + k, dot)
            if with_x != 0:
                var row = x.unsafe_offset((first + s) * DIM + t)
                var dot = Float32(0)
                var square = Float32(0)
                comptime for i in range(EACH):
                    var one = row[unsafe_offset=i * THREADS]
                    dot += one * asked[unsafe_offset=i * THREADS + t]
                    square += one * one
                add(at + count, dot)
                add(at + count + 1, square)
            comptime if CONTROLLED:
                for k in range(banked):
                    var row = bank.unsafe_offset(((first + s) * banked + k) * DIM + t)
                    var dot = Float32(0)
                    comptime for i in range(EACH):
                        dot += row[unsafe_offset=i * THREADS] * asked_bank[unsafe_offset=i * THREADS + t]
                    add(at + count + 2 + k, dot)
    add_up(TOKENS * STATES)

    # 2. The mixture, and that of the bank
    var root = sqrt(Float32(DIM))
    comptime for s in range(TOKENS):
        if s < here:
            var at = s * STATES
            var to = mine.unsafe_offset(s * EACH)
            var by_x = Float32(0)
            var score_x = Float32.min
            if with_x != 0:
                by_x = 1 / sqrt(sums[unsafe_offset=at + count + 1] / Float32(DIM) + Float32(EPSILON))
                score_x = sums[unsafe_offset=at + count] * by_x / root
            var best = score_x
            for k in range(count):
                best = max(best, sums[unsafe_offset=at + k] / root)
            var share_x = exp(score_x - best) if with_x != 0 else Float32(0)
            var all = share_x
            for k in range(count):
                all += exp(sums[unsafe_offset=at + k] / root - best)
            comptime for i in range(EACH):
                to[unsafe_offset=i] = 0
            if with_x != 0:
                var row = x.unsafe_offset((first + s) * DIM + t)
                comptime for i in range(EACH):
                    to[unsafe_offset=i] = row[unsafe_offset=i * THREADS] * by_x * share_x / all
            for k in range(count):
                var share = exp(sums[unsafe_offset=at + k] / root - best) / all
                var row = states.unsafe_offset(((first + s) * count + k) * DIM + t)
                comptime for i in range(EACH):
                    to[unsafe_offset=i] += share * row[unsafe_offset=i * THREADS]
            comptime if CONTROLLED:
                var told = message.unsafe_offset(s * EACH)
                var places = sums.unsafe_offset(at + count + 2)
                best = Float32.min
                for k in range(banked):
                    best = max(best, places[unsafe_offset=k] / root)
                all = 0
                for k in range(banked):
                    all += exp(places[unsafe_offset=k] / root - best)
                comptime for i in range(EACH):
                    told[unsafe_offset=i] = 0
                for k in range(banked):
                    var share = exp(places[unsafe_offset=k] / root - best) / all
                    var row = bank.unsafe_offset(((first + s) * banked + k) * DIM + t)
                    comptime for i in range(EACH):
                        told[unsafe_offset=i] += share * row[unsafe_offset=i * THREADS]

    # 3. As much of the bank's as is wanted, and less of the other
    comptime if CONTROLLED:
        comptime for s in range(TOKENS):
            if s < here:
                var square = Float32(0)
                var square_told = Float32(0)
                comptime for i in range(EACH):
                    square += mine[unsafe_offset=s * EACH + i] * mine[unsafe_offset=s * EACH + i]
                    square_told += message[unsafe_offset=s * EACH + i] * message[unsafe_offset=s * EACH + i]
                add(2 * s, square)
                add(2 * s + 1, square_told)
        add_up(2 * TOKENS)
        var by = StaticTuple[Float32, 2 * TOKENS](fill=0)
        comptime for s in range(2 * TOKENS):
            by[s] = 1 / sqrt(sums[unsafe_offset=s] / Float32(DIM) + Float32(EPSILON)) if s // 2 < here else 0
        comptime if BEGIN:
            var begun = all_begun.unsafe_offset(first * _begun_size[DIM, RANK]())
            comptime for i in range(EACH):
                begun[unsafe_offset=i * THREADS + t] = mine[unsafe_offset=i]
                begun[unsafe_offset=DIM + i * THREADS + t] = message[unsafe_offset=i]
            if t < 2:
                begun[unsafe_offset=2 * DIM + t] = by[t]
            return
        for r in range(RANK):
            var row = down.unsafe_offset(r * 2 * DIM + t)
            var made = StaticTuple[Float32, TOKENS](fill=0)
            comptime for i in range(EACH):
                var a = row[unsafe_offset=i * THREADS]
                var b = row[unsafe_offset=DIM + i * THREADS]
                comptime for s in range(TOKENS):
                    if s < here:
                        made[s] += a * by[2 * s] * mine[unsafe_offset=s * EACH + i] + b * by[2 * s + 1] * message[unsafe_offset=s * EACH + i]
            comptime for s in range(TOKENS):
                add(s * RANK + r, made[s])
        add_up(TOKENS * RANK)
        comptime for i in range(EACH):
            var row = (i * THREADS + t) * RANK
            var more = StaticTuple[Float32, TOKENS](fill=0)
            var less = StaticTuple[Float32, TOKENS](fill=0)
            for r in range(RANK):
                var a = gain[unsafe_offset=row + r]
                var b = forget[unsafe_offset=row + r]
                comptime for s in range(TOKENS):
                    more[s] += a * sums[unsafe_offset=s * RANK + r]
                    less[s] += b * sums[unsafe_offset=s * RANK + r]
            comptime for s in range(TOKENS):
                if s < here:
                    var one = mine[unsafe_offset=s * EACH + i]
                    mine[unsafe_offset=s * EACH + i] = one - tanh(less[s]) * one + tanh(more[s]) * message[unsafe_offset=s * EACH + i]

    # 4. The norm
    comptime for s in range(TOKENS):
        if s < here:
            var square = Float32(0)
            comptime for i in range(EACH):
                square += mine[unsafe_offset=s * EACH + i] * mine[unsafe_offset=s * EACH + i]
            add(s, square)
    add_up(TOKENS)
    comptime for s in range(TOKENS):
        if s < here:
            var by = 1 / sqrt(sums[unsafe_offset=s] / Float32(DIM) + epsilon)
            comptime for i in range(EACH):
                var j = i * THREADS + t
                y[unsafe_offset=(first + s) * DIM + j] = (mine[unsafe_offset=s * EACH + i] * by * norm[unsafe_offset=j]).cast[Y]()


# A few tokens with a bank. For each, `begun` has the mixture [DIM], the message [DIM], what evens them [2], and `down` times both [RANK]

comptime ROW_THREADS = 128


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(ROW_THREADS)))
@__name(t"mixing_states_down_{DIM}_{RANK}")
def _down_kernel[DIM: Int, RANK: Int](all_begun: MutPointer[Float32, MutUntrackedOrigin], down: ImmPointer[Float32, ImmUntrackedOrigin]):
    """Each block makes one number of the RANK, for one token."""
    comptime EACH = DIM // ROW_THREADS
    var t = Int(thread_idx.x)
    var r = Int(block_idx.x) % RANK
    var begun = all_begun.unsafe_offset(Int(block_idx.x) // RANK * _begun_size[DIM, RANK]())
    var row = down.unsafe_offset(r * 2 * DIM + t)
    var parts = unsafe_stack_allocation[ROW_THREADS // 32, Float32, address_space=.shared]()
    var own = Float32(0)
    var told = Float32(0)
    comptime for i in range(EACH):
        own += row[unsafe_offset=i * ROW_THREADS] * begun[unsafe_offset=i * ROW_THREADS + t]
        told += row[unsafe_offset=DIM + i * ROW_THREADS] * begun[unsafe_offset=DIM + i * ROW_THREADS + t]
    var sum = warp.sum(own * begun[unsafe_offset=2 * DIM] + told * begun[unsafe_offset=2 * DIM + 1])
    if t % 32 == 0:
        parts[unsafe_offset=t // 32] = sum
    barrier()
    if t == 0:
        sum = 0
        comptime for w in range(ROW_THREADS // 32):
            sum += parts[unsafe_offset=w]
        begun[unsafe_offset=2 * DIM + 2 + r] = sum


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(ROW_THREADS)))
@__name(t"mixing_states_gate_{DIM}_{RANK}")
def _gate_kernel[
    DIM: Int, RANK: Int
](all_begun: MutPointer[Float32, MutUntrackedOrigin], gain: ImmPointer[Float32, ImmUntrackedOrigin], forget: ImmPointer[Float32, ImmUntrackedOrigin]):
    """Each thread makes one number of the DIM, in the mixture's place."""
    comptime BLOCKS = DIM // ROW_THREADS
    var j = Int(block_idx.x) % BLOCKS * ROW_THREADS + Int(thread_idx.x)
    var begun = all_begun.unsafe_offset(Int(block_idx.x) // BLOCKS * _begun_size[DIM, RANK]())
    var down = begun.unsafe_offset(2 * DIM + 2)
    var more = SIMD[DType.float32, 4](0)
    var less = SIMD[DType.float32, 4](0)
    comptime for r in range(RANK // 4):
        var by = down.unsafe_offset(4 * r).unsafe_load[width=4, alignment=4]()
        more += gain.unsafe_offset(j * RANK + 4 * r).unsafe_load[width=4]() * by
        less += forget.unsafe_offset(j * RANK + 4 * r).unsafe_load[width=4]() * by
    var one = begun[unsafe_offset=j]
    begun[unsafe_offset=j] = one - tanh(less.reduce_add()) * one + tanh(more.reduce_add()) * begun[unsafe_offset=DIM + j]


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS)))
@__name(t"mixing_states_end_{Y}_{DIM}_{RANK}")
def _end_kernel[
    Y: DType, DIM: Int, RANK: Int
](all_y: MutPointer[Scalar[Y], MutUntrackedOrigin], all_begun: ImmPointer[Float32, ImmUntrackedOrigin], norm: ImmPointer[Float32, ImmUntrackedOrigin], epsilon: Float32):
    """The norm. Each block makes one token."""
    var y = all_y.unsafe_offset(Int(block_idx.x) * DIM)
    var begun = all_begun.unsafe_offset(Int(block_idx.x) * _begun_size[DIM, RANK]())
    comptime EACH = DIM // THREADS
    var t = Int(thread_idx.x)
    var parts = unsafe_stack_allocation[WARPS, Float32, address_space=.shared]()
    var square = Float32(0)
    comptime for i in range(EACH):
        square += begun[unsafe_offset=i * THREADS + t] * begun[unsafe_offset=i * THREADS + t]
    square = warp.sum(square)
    if t % 32 == 0:
        parts[unsafe_offset=t // 32] = square
    barrier()
    square = 0
    comptime for w in range(WARPS):
        square += parts[unsafe_offset=w]
    var by = 1 / sqrt(square / Float32(DIM) + epsilon)
    comptime for i in range(EACH):
        var j = i * THREADS + t
        y[unsafe_offset=j] = (begun[unsafe_offset=j] * by * norm[unsafe_offset=j]).cast[Y]()


@extensibility.register("mixing.states")
struct MixingStates:
    """`states` [tokens, states, DIM]: earlier ones, evened (an RMS norm without weights). If `with_x`, x [tokens, DIM] is one more, still to be
    evened. A token gets their mixture, by the softmax of what each times `asked` [asks, DIM], row `row`, gives, over the root of DIM.

    CONTROLLED: `bank` [tokens, states, DIM] is mixed in the same way with `asked_bank` [1, DIM]: the message. Both together, evened, go
    through `down` [RANK, 2 DIM]; tanh of `gain` and `forget` [DIM, RANK] times that say how much of the message is added, and how much
    of the mixture is taken away. Without, all these may be of any shape.

    In the end an RMS norm with the weights `norm` [DIM] and `epsilon`. The result is of type Y, bfloat16 or float32.
    """

    @staticmethod
    def workspace_size[Y: DType, DIM: Int, RANK: Int, CONTROLLED: Bool](
        x: Some[Tensor],
        states: Some[Tensor],
        asked: Some[Tensor],
        norm: Some[Tensor],
        bank: Some[Tensor],
        asked_bank: Some[Tensor],
        down: Some[Tensor],
        gain: Some[Tensor],
        forget: Some[Tensor],
    ) -> Int:
        return FEW * _begun_size[DIM, RANK]() * 4

    @staticmethod
    def execute[Y: DType, DIM: Int, RANK: Int, CONTROLLED: Bool](
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        states: Some[Input & Tensor],
        asked: Some[Input & Tensor],
        norm: Some[Input & Tensor],
        bank: Some[Input & Tensor],
        asked_bank: Some[Input & Tensor],
        down: Some[Input & Tensor],
        gain: Some[Input & Tensor],
        forget: Some[Input & Tensor],
        row: UInt32,
        with_x: UInt32,
        epsilon: Float32,
        ws: Some[Workspace],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(states), TileTensorable)
        comptime assert conforms_to(type_of(asked), TileTensorable)
        comptime assert conforms_to(type_of(norm), TileTensorable)
        comptime assert conforms_to(type_of(bank), TileTensorable)
        comptime assert conforms_to(type_of(asked_bank), TileTensorable)
        comptime assert conforms_to(type_of(down), TileTensorable)
        comptime assert conforms_to(type_of(gain), TileTensorable)
        comptime assert conforms_to(type_of(forget), TileTensorable)
        comptime assert DIM % THREADS == 0 and (RANK % 4 == 0 or not CONTROLLED), "every thread has the same number of a token's numbers"
        var x_t = x.to_tile_tensor[.float32]()
        var states_t = states.to_tile_tensor[.float32]()
        var bank_t = bank.to_tile_tensor[.float32]()
        var tokens = Int(x_t.dim[0]())
        var count = Int(states_t.dim[1]())
        var banked = 0
        var fits = Int(x_t.dim[1]()) == DIM and Int(states_t.dim[0]()) == tokens and Int(states_t.dim[2]()) == DIM
        comptime if CONTROLLED:
            banked = Int(bank_t.dim[1]())
            fits = fits and Int(bank_t.dim[0]()) == tokens and Int(bank_t.dim[2]()) == DIM
        if not fits or count + 2 + banked > STATES:
            raise Error("mixing.states: shapes do not fit")

        var begun = ws_mut[.float32](ws, FEW * _begun_size[DIM, RANK]() * 4)

        @always_inline
        def launch[TOKENS: Int]() raises {imm}:
            ctx.enqueue_function[_states_kernel[Y, DIM, RANK, TOKENS, CONTROLLED, CONTROLLED and TOKENS == 1]](
                mut_ptr[Y](output), begun,
                as_imm(x_t.unsafe_ptr()),
                as_imm(states_t.unsafe_ptr()),
                imm_ptr[.float32](asked).unsafe_offset(Int(row) * DIM),
                imm_ptr[.float32](norm),
                as_imm(bank_t.unsafe_ptr()),
                imm_ptr[.float32](asked_bank),
                imm_ptr[.float32](down),
                imm_ptr[.float32](gain),
                imm_ptr[.float32](forget),
                Int32(tokens), Int32(count), Int32(banked), Int32(Int(with_x)), epsilon,
                grid_dim=(tokens + TOKENS - 1) // TOKENS, block_dim=THREADS)

        if CONTROLLED and tokens <= FEW:
            launch[1]()
            comptime if CONTROLLED:
                ctx.enqueue_function[_down_kernel[DIM, RANK]](begun, imm_ptr[.float32](down), grid_dim=tokens * RANK, block_dim=ROW_THREADS)
                ctx.enqueue_function[_gate_kernel[DIM, RANK]](
                    begun, imm_ptr[.float32](gain), imm_ptr[.float32](forget), grid_dim=tokens * (DIM // ROW_THREADS), block_dim=ROW_THREADS)
                ctx.enqueue_function[_end_kernel[Y, DIM, RANK]](
                    mut_ptr[Y](output), begun.as_imm(), imm_ptr[.float32](norm), epsilon, grid_dim=tokens, block_dim=THREADS)
        elif tokens <= FEW:
            launch[1]()
        else:
            launch[8]()
