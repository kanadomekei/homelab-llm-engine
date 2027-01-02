"""The three steps of `expert_cache.moe` (moe.mojo), as one kernel: its first blocks copy missing experts while the others compute.

    step 0   the first matrix of the experts that are here     | copies the new ones' first matrix
    step 1   the new ones' first matrix, the others' second    | copies the new ones' second matrix
    step 2   the new ones' second matrix
"""

from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from std.memory import unsafe_stack_allocation
from std.utils import StaticTuple

from shared.cache_state import *
from shared.forms import Weights, _packed
from ..device import TILE, _product_tile
from ..products.matrix import Matrix, Rows
from ..products.numbers import Activation
from ..products.one_token import MOE_MAX_FFN, MOE_THREADS, MOE_TILE, _gemv_floats, _gemv_whole

comptime MOE_COPY_BLOCKS = 4096 // MOE_THREADS
"""So many threads read from RAM at once. More is slower: with 65,536, too many reads compete for the PCIe link."""
comptime Columns[MANY: Bool] = TILE if MANY else MOE_TILE  # how many output columns a block makes


@always_inline
def _copy_new[BYTES: Int](
    pool: MutPointer[UInt8, MutUntrackedOrigin],
    host: ImmPointer[UInt8, ImmUntrackedOrigin],
    state: ImmPointer[Int32, ImmUntrackedOrigin],
    misses: Int,
    block: Int,
):
    """Brings one matrix, of BYTES, of each missing expert from RAM into its slot. MOE_COPY_BLOCKS blocks share the work."""
    comptime PIECES = BYTES // 16
    var piece = block * MOE_THREADS + Int(thread_idx.x)
    while piece < misses * PIECES:
        var m = piece // PIECES
        var at = 16 * (piece - m * PIECES)
        var slot = Int(state[unsafe_offset=MISS_SLOT + m])
        var expert = Int(state[unsafe_offset=MISS_EXPERT + m])
        var data = host.unsafe_offset(expert * BYTES + at).unsafe_load[width=16, alignment=16]()
        pool.unsafe_offset(slot * BYTES + at).unsafe_store[width=16, alignment=16](0, data)
        piece += MOE_COPY_BLOCKS * MOE_THREADS


@always_inline
def _is_new(state: ImmPointer[Int32, ImmUntrackedOrigin], misses: Int, slot: Int) -> Bool:
    """Whether the expert in this slot is one of those that this pass brings."""
    for m in range(misses):
        if Int(state[unsafe_offset=MISS_SLOT + m]) == slot:
            return True
    return False


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MOE_THREADS)))
@__name(t"expert_cache_moe_{STAGE}_{MANY}")
def _moe_kernel[
    dtype: DType, STAGE: Int, Act: Activation, MANY: Bool, Form: Weights, K: Int, DIM: Int, FFN: Int
](
    y: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    h: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    x: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    whole_x: ImmPointer[UInt8, ImmUntrackedOrigin],
    whole_h: MutPointer[UInt8, MutUntrackedOrigin],
    pool_a: MutPointer[UInt8, MutUntrackedOrigin],
    pool_b: MutPointer[UInt8, MutUntrackedOrigin],
    bias_a: ImmPointer[Float32, ImmUntrackedOrigin],
    bias_b: ImmPointer[Float32, ImmUntrackedOrigin],
    host: ImmPointer[UInt8, ImmUntrackedOrigin],
    state: ImmPointer[Int32, ImmUntrackedOrigin],
    order: ImmPointer[UInt32, ImmUntrackedOrigin],
    starts: ImmPointer[UInt32, ImmUntrackedOrigin],
    turns_arg: Int32,
):
    """Runs one step of `expert_cache.moe`. The first blocks copy, so they start at once; the rest compute."""
    var turns = Int(turns_arg)
    var misses = Int(state[unsafe_offset=MISSES])
    var block = Int(block_idx.x)
    comptime if STAGE < 2:
        if block < MOE_COPY_BLOCKS:
            _copy_new[_packed((2 if STAGE == 0 else 1) * FFN * DIM, Form.BITS)](pool_a if STAGE == 0 else pool_b, host, state, misses, block)
            return
        block -= MOE_COPY_BLOCKS

    # The blocks take turns at the slots in use; there are at most `turns` of them. `up` makes h from x with the first matrix; otherwise y from h with the second.
    var up_blocks = turns * (2 * FFN // Columns[MANY])
    var up = STAGE == 0 or (STAGE == 1 and block < up_blocks)
    comptime if STAGE == 1:
        if not up:
            block -= up_blocks
    # Many tokens: one expert after the other, so that the blocks at work share its weights and its rows in the GPU's cache.
    var tiles = (2 * FFN if up else DIM) // Columns[MANY]
    var turn = block // tiles if MANY else block % turns
    var tile = block % tiles if MANY else block // turns
    if turn >= Int(state[unsafe_offset=USED]):
        return
    var slot = Int(state[unsafe_offset=USED_SLOT + turn])
    # Step 0: up for the experts already here. Step 1: up for the new ones, down for the others. Step 2: down for the new ones.
    if _is_new(state, misses, slot) != (STAGE == 2 or (STAGE == 1 and up)):
        return
    var expert = Int(state[unsafe_offset=OWNER + slot]) - 1
    var start = Int(starts[unsafe_offset=expert])
    var count = Int(starts[unsafe_offset=expert + 1]) - start
    comptime FLOATS = Form.FLOATS and not MANY
    var ready = unsafe_stack_allocation[MOE_MAX_FFN if FLOATS else 1, Float32, address_space=.shared]().unsafe_origin_cast[MutUntrackedOrigin]()
    if up:
        comptime if STAGE < 2:
            var matrix = Matrix[Form, 2 * FFN, DIM](pool_a.as_imm(), slot, bias_a, expert)
            var rows = Rows[K](start, count, order)
            comptime if MANY:
                _product_tile[GATED=True, Act=Act](whole_h, whole_x, matrix, rows, tile)
            elif FLOATS:
                _gemv_floats[False](h, x, matrix, rows, tile, ready)
            else:
                _gemv_whole(h, whole_x, matrix, rows, tile)
    else:
        comptime if STAGE > 0:
            var matrix = Matrix[Form, DIM, FFN](pool_b.as_imm(), slot, bias_b, expert)
            var rows = Rows(start, count)
            comptime if MANY:
                _product_tile(y, whole_h.as_imm(), matrix, rows, tile)
            elif FLOATS:
                _gemv_floats[True, Act](y, h.as_imm(), matrix, rows, tile, ready)
            else:
                _gemv_whole(y, whole_h.as_imm(), matrix, rows, tile)
