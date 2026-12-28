"""`expert_cache.moe`: one layer's experts, computed while the missing ones are copied into VRAM. What the engine uses.

All expert weights live in pinned host memory. The GPU holds a pool with fewer slots per layer.
One layer's experts are two matrices, each with its own pool. Their weights are in one of the forms of
products/weights.mojo. Weights and scales are copied together.

The CPU never waits for the GPU. If a call needs more distinct experts than there are slots, it works in passes: first the
experts already in VRAM and as many new ones as fit, then the rest in their place.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from extensibility.workspace import Workspace
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.memory import unsafe_stack_allocation
from std.sys import size_of
from std.utils import StaticTuple

from ..pointers import as_imm, as_mut, imm_ptr, mut_ptr, side_by_side, ws_mut
from ..products.many_tokens import TILE, _product_tile
from ..products.numbers import SILU, _rounded
from ..products.one_token import MOE_MAX_FFN, MOE_THREADS, MOE_TILE, _gemv_floats, _gemv_whole, _round
from ..products.weights import FormOf, Weights, _packed, _unpacked
from .lookup import COPY_BLOCK, COPY_GRID, _resolve
from .state import *

comptime MOE_COPY_BLOCKS = COPY_GRID * COPY_BLOCK // MOE_THREADS  # as many reading threads as in lookup.mojo
comptime FEW = 8  # up to so many experts in use, each block works for one alone: that is faster for a single token
comptime Columns[MANY: Bool] = TILE if MANY else MOE_TILE  # how many output columns a block makes


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MOE_THREADS)))
@__name(t"expert_cache_moe_{STAGE}_{MANY}")
def _moe_kernel[
    dtype: DType, STAGE: Int, ACT: Int, MANY: Bool, Form: Weights, K: Int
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
    dim_arg: Int32,
    ffn_arg: Int32,
):
    """Runs one step of `expert_cache.moe`. The first blocks copy, so they start at once; the rest compute."""
    var turns = Int(turns_arg)
    var dim = Int(dim_arg)
    var ffn = Int(ffn_arg)
    var misses = Int(state[unsafe_offset=MISSES])
    var block = Int(block_idx.x)
    comptime if STAGE < 2:
        if block < MOE_COPY_BLOCKS:
            var pool = pool_a if STAGE == 0 else pool_b
            var pieces = _packed((2 if STAGE == 0 else 1) * ffn * dim, Form.BITS) // 16
            var total = misses * pieces
            var piece = block * MOE_THREADS + Int(thread_idx.x)
            while piece < total:
                var m = piece // pieces
                var at = 16 * (piece - m * pieces)
                var slot = Int(state[unsafe_offset=MISS_SLOT + m])
                var expert = Int(state[unsafe_offset=MISS_EXPERT + m])
                var data = host.unsafe_offset(expert * 16 * pieces + at).unsafe_load[width=16, alignment=16]()
                pool.unsafe_offset(slot * 16 * pieces + at).unsafe_store[width=16, alignment=16](0, data)
                piece += MOE_COPY_BLOCKS * MOE_THREADS
            return
        block -= MOE_COPY_BLOCKS

    # The blocks take turns at the slots in use; there are at most `turns` of them. `up` makes h from x with the first matrix; otherwise y from h with the second.
    var up_blocks = turns * (2 * ffn // Columns[MANY])
    var up = STAGE == 0 or (STAGE == 1 and block < up_blocks)
    comptime if STAGE == 1:
        if not up:
            block -= up_blocks
    # Many tokens: one expert after the other, so that the blocks at work share its weights and its rows in the GPU's cache.
    var tiles = (2 * ffn if up else dim) // Columns[MANY]
    var turn = block // tiles if MANY else block % turns
    var tile = block % tiles if MANY else block // turns
    if turn >= Int(state[unsafe_offset=USED]):
        return
    var slot = Int(state[unsafe_offset=USED_SLOT + turn])
    var missing = False
    for m in range(misses):
        if Int(state[unsafe_offset=MISS_SLOT + m]) == slot:
            missing = True
    # Step 0: up for the experts already here. Step 1: up for the new ones, down for the others. Step 2: down for the new ones.
    if missing != (STAGE == 2 or (STAGE == 1 and up)):
        return
    var expert = Int(state[unsafe_offset=OWNER + slot]) - 1
    var start = Int(starts[unsafe_offset=expert])
    var rows = Int(starts[unsafe_offset=expert + 1]) - start
    comptime FLOATS = Form.FLOATS and not MANY
    var ready = unsafe_stack_allocation[MOE_MAX_FFN if FLOATS else 1, Float32, address_space=.shared]().unsafe_origin_cast[MutUntrackedOrigin]()
    if up:
        comptime if STAGE < 2:
            var matrix = pool_a.as_imm().unsafe_offset(slot * _packed(2 * ffn * dim, Form.BITS))
            var scales = matrix.unsafe_offset(2 * ffn * dim * Form.BITS // 8).unsafe_bitcast[Float16]()
            var bias = bias_a.unsafe_offset(expert * 2 * ffn if Form.BIASED else expert if Form.TIMES else 0)
            comptime if MANY:
                _product_tile[Form, K, True, ACT](whole_h, whole_x, _rounded(dim), matrix, scales, start, rows, tile, 2 * ffn, dim, bias, order)
            elif FLOATS:
                _gemv_floats[Form, False, SHUFFLED=K](h, x, matrix, scales, start, rows, tile, 2 * ffn, dim, ready, order)
            else:
                _gemv_whole[Form, K](h, whole_x, _rounded(dim), matrix, start, rows, tile, 2 * ffn, dim, bias, order)
    else:
        comptime if STAGE > 0:
            var matrix = pool_b.as_imm().unsafe_offset(slot * _packed(dim * ffn, Form.BITS))
            var scales = matrix.unsafe_offset(dim * ffn * Form.BITS // 8).unsafe_bitcast[Float16]()
            var bias = bias_b.unsafe_offset(expert * dim if Form.BIASED else expert if Form.TIMES else 0)
            comptime if MANY:
                _product_tile[Form](y, whole_h.as_imm(), _rounded(ffn), matrix, scales, start, rows, tile, dim, ffn, bias, order)
            elif FLOATS:
                _gemv_floats[Form, True, ACT](y, h.as_imm(), matrix, scales, start, rows, tile, dim, ffn, ready, order)
            else:
                _gemv_whole[Form](y, whole_h.as_imm(), _rounded(ffn), matrix, start, rows, tile, dim, ffn, bias, order)


def _check_pool(pool: Some[Tensor], host: Some[Tensor], num_slots: Int, num_experts: Int) raises:
    """Whether a pool and its copy in RAM hold experts of the same size."""
    comptime assert conforms_to(type_of(pool), TileTensorable)
    comptime assert conforms_to(type_of(host), TileTensorable)
    comptime assert type_of(pool).rank == 3 and type_of(host).rank == 3, "pool and host must be [slots or experts, out, bytes]"
    comptime assert type_of(pool).dtype == .uint8 and type_of(host).dtype == .uint8, "the experts must be packed weights"
    var p = pool.to_tile_tensor[.uint8]()
    var h = host.to_tile_tensor[.uint8]()
    if Int(p.dim[0]()) != num_slots or Int(h.dim[0]()) != num_experts or Int(h.dim[1]()) != Int(p.dim[1]()) or Int(h.dim[2]()) != Int(p.dim[2]()):
        raise Error("expert_cache: pool and host shapes do not match")


def _pieces[dtype: DType](tokens: Int, rows: Int, dim: Int, ffn: Int) -> Tuple[Int, Int, Int]:
    """The working space: `h`, `whole_x` and `whole_h`."""
    return side_by_side(FEW * 2 * ffn * size_of[Scalar[dtype]](), tokens * _rounded(dim), rows * _rounded(ffn))


@extensibility.register("expert_cache.moe")
struct ExpertCacheMoe:
    """Finds a slot for every expert in use and computes the experts' SwiGLU while the missing ones are copied.

    `x` holds the tokens. Each uses K experts, which makes K rows of work; `order` lists the rows by expert (row r is token r / K),
    and `starts` [experts + 1] says where each expert's begin. `y` is in that order.
    Takes as many passes as it needs when the experts do not all fit.
    `h`, `whole_x` and `whole_h` are working space: the first matrix's output, and both matrices' inputs in 8 bits, 5 / 4 bytes a number.
    `h` has FEW rows and is not used for more. The new experts' weights arrive in `pool_a` and `pool_b`.
    `bias_a` and `bias_b` are [experts, output rows], for the forms that have biases, or [experts, 1], for those with TIMES. They are
    not read otherwise.
    ACT is the activation, as in products/numbers.mojo, and FORM the form of the weights, as in products/weights.mojo.
    The last dimension of the pools and hosts is in bytes, scales included: k * 9 / 16, or k * 17 / 16 with 8 bits.
    """

    @staticmethod
    def workspace_size[ACT: Int, FORM: Int, K: Int](
        x: Some[Tensor],
        order: Some[Tensor],
        starts: Some[Tensor],
        state: Some[Tensor],
        pool_a: Some[Tensor],
        pool_b: Some[Tensor],
        host_a: Some[Tensor],
        host_b: Some[Tensor],
        bias_a: Some[Tensor],
        bias_b: Some[Tensor],
    ) -> Int:
        var tokens = Int(x.shape()[0].value())
        var rows = Int(order.shape()[0].value())
        comptime Form: Weights = FormOf[FORM]
        var dim = _unpacked(Int(pool_a.shape()[2].value()), Form.BITS)
        var ffn = _unpacked(Int(pool_b.shape()[2].value()), Form.BITS)
        return _pieces[type_of(x).dtype](tokens, rows, dim, ffn)[2]

    @staticmethod
    def execute[ACT: Int, FORM: Int, K: Int](
        y: Some[Output & Tensor],
        x: Some[Input & Tensor],
        order: Some[Input & Tensor],
        starts: Some[Input & Tensor],
        state: Some[MutableInput & Tensor],
        pool_a: Some[MutableInput & Tensor],
        pool_b: Some[MutableInput & Tensor],
        host_a: Some[Input & Tensor],
        host_b: Some[Input & Tensor],
        bias_a: Some[Input & Tensor],
        bias_b: Some[Input & Tensor],
        layer: UInt32,
        ws: Some[Workspace],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(order), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(starts), TileTensorable)
        comptime assert conforms_to(type_of(state), TileTensorable)
        comptime assert conforms_to(type_of(pool_a), TileTensorable)
        comptime assert conforms_to(type_of(pool_b), TileTensorable)
        comptime assert conforms_to(type_of(host_a), TileTensorable)
        comptime assert conforms_to(type_of(host_b), TileTensorable)
        comptime assert conforms_to(type_of(bias_a), TileTensorable)
        comptime assert conforms_to(type_of(bias_b), TileTensorable)
        comptime D = type_of(x).dtype
        comptime Form: Weights = FormOf[FORM]
        var pa = pool_a.to_tile_tensor[.uint8]()
        var pb = pool_b.to_tile_tensor[.uint8]()
        var num_slots = Int(pa.dim[0]())
        var dim = _unpacked(Int(pa.dim[2]()), Form.BITS)
        var ffn = _unpacked(Int(pb.dim[2]()), Form.BITS)
        var num_experts = Int(host_a.to_tile_tensor[.uint8]().dim[0]())
        _check_pool(pool_a, host_a, num_slots, num_experts)
        _check_pool(pool_b, host_b, num_slots, num_experts)
        if Int(pa.dim[1]()) != 2 * ffn or Int(pb.dim[1]()) != dim:
            raise Error("expert_cache: the pools must be [slots, 2 * ffn, dim] and [slots, dim, ffn]")
        if dim % Form.BLOCK != 0 or ffn % Form.BLOCK != 0:
            raise Error("expert_cache: with this form of weights dim and ffn must be multiples of ", Form.BLOCK)
        if Form.FLOATS and ffn > MOE_MAX_FFN:
            raise Error("expert_cache: ffn must be at most ", MOE_MAX_FFN)
        var ba = bias_a.to_tile_tensor[.float32]()
        var bb = bias_b.to_tile_tensor[.float32]()
        comptime if Form.BIASED:
            if Int(ba.dim[0]()) != num_experts or Int(ba.dim[1]()) != 2 * ffn or Int(bb.dim[0]()) != num_experts or Int(bb.dim[1]()) != dim:
                raise Error("expert_cache: the biases must be [experts, 2 * ffn] and [experts, dim]")
        comptime if Form.TIMES:
            if Int(ba.dim[0]()) != num_experts or Int(ba.dim[1]()) != 1 or Int(bb.dim[0]()) != num_experts or Int(bb.dim[1]()) != 1:
                raise Error("expert_cache: there must be one number for each expert")
        var state_t = state.to_tile_tensor[.int32]()
        if Int(state_t.dim[1]()) != STATE_WIDTH or Int(layer) >= Int(state_t.dim[0]()):
            raise Error("expert_cache: bad state shape or layer")
        var starts_t = starts.to_tile_tensor[.uint32]()
        if Int(starts_t.dim[0]()) != num_experts + 1:
            raise Error("expert_cache: starts must be [experts + 1]")
        var state_row = state_t.unsafe_ptr().unsafe_offset(Int(layer) * STATE_WIDTH)
        var new = state_row.unsafe_offset(MISSES).as_imm()  # how many experts a pass brings
        var order_t = order.to_tile_tensor[.uint32]()
        var tokens = Int(x.to_tile_tensor[D]().dim[0]())
        var rows = Int(order_t.dim[0]())
        var most = min(num_experts, rows)  # no more experts in use than rows
        var turns = min(num_slots, most)
        if rows != tokens * K:
            raise Error("expert_cache: `order` must have K rows for each token")
        var off_wx, off_wh, total = _pieces[D](tokens, rows, dim, ffn)
        var h_p = ws_mut[D](ws, total, 0)
        var whole_x_p = ws_mut[.uint8](ws, total, off_wx)
        var whole_h_p = ws_mut[.uint8](ws, total, off_wh)

        def send[MANY: Bool]() raises {imm}:
            var up_blocks = turns * (2 * ffn // Columns[MANY])
            var down_blocks = turns * (dim // Columns[MANY])
            comptime for STAGE in range(3):
                comptime if not Form.FLOATS and not MANY and STAGE > 0:  # what the step before made becomes the second matrix's input; without new experts the last step made nothing
                    _round[True, ACT](whole_h_p, h_p.as_imm(), new, rows, ffn, _rounded(ffn), STAGE == 2, ctx)
                var host = imm_ptr[.uint8](host_a)
                comptime if STAGE == 1:
                    host = imm_ptr[.uint8](host_b)
                var grid = MOE_COPY_BLOCKS + up_blocks
                comptime if STAGE == 1:
                    grid += down_blocks
                comptime if STAGE == 2:
                    grid = down_blocks
                ctx.enqueue_function[_moe_kernel[D, STAGE, ACT, MANY, Form, K]](
                    mut_ptr[D](y),
                    h_p,
                    imm_ptr[D](x),
                    whole_x_p.as_imm(),
                    whole_h_p,
                    as_mut(pa.unsafe_ptr()),
                    as_mut(pb.unsafe_ptr()),
                    as_imm(ba.unsafe_ptr()),
                    as_imm(bb.unsafe_ptr()),
                    host,
                    as_imm(state_row),
                    as_imm(order_t.unsafe_ptr()),
                    as_imm(starts_t.unsafe_ptr()),
                    Int32(turns),
                    Int32(dim),
                    Int32(ffn),
                    grid_dim=grid,
                    block_dim=MOE_THREADS,
                )

        if most > FEW or not Form.FLOATS:
            _round[False, SILU](whole_x_p, x.to_tile_tensor[D]().unsafe_ptr().as_imm(), new, tokens, dim, _rounded(dim), False, ctx)
        for turn in range((most + num_slots - 1) // num_slots):
            _resolve(starts_t.unsafe_ptr().as_imm().unsafe_bitcast[Int32](), state_row, num_experts, num_slots, ctx, turn)
            if most <= FEW:
                send[False]()
            else:
                send[True]()
