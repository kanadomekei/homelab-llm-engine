"""`expert_cache.moe`: one layer's experts, computed while the missing ones are copied into VRAM. What the engine uses.

All expert weights live in pinned host memory. The GPU holds a pool with fewer slots per layer.
One layer's experts are two matrices, each with its own pool. Their weights are bfloat16 like the tokens, or 8-bit whole
numbers with one scale per output row (those scales are small, so all of them stay in VRAM), or 4 bits (see product.mojo),
where weights and scales are copied together.

The CPU never waits for the GPU. If a call needs more distinct experts than there are slots, it works in passes: first the
experts already in VRAM and as many new ones as fit, then the rest in their place.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.memory import unsafe_stack_allocation
from std.sys.info import size_of
from std.utils import StaticTuple

from .lookup import COPY_BLOCK, COPY_GRID, _resolve
from .numbers import MXFP4, Q4_0, Q4_K, SILU, _rounded
from .product import MOE_MAX_FFN, MOE_THREADS, MOE_TILE, SHARED_ROWS, _gemv_block, _gemv_whole, _matrix_bytes, _round
from .state import *
from .tiles import TILE, _product_tile

comptime MOE_COPY_BLOCKS = COPY_GRID * COPY_BLOCK // MOE_THREADS  # as many reading threads as in lookup.mojo


@always_inline
def _columns[W: DType, ROWS: Int]() -> Int:
    """How many output columns a block makes."""
    return TILE if W == DType.uint8 and ROWS > 1 else MOE_TILE


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MOE_THREADS)))
@__name(t"expert_cache_moe_{STAGE}_{ROWS}")
def _moe_kernel[
    dtype: DType, W: DType, STAGE: Int, ACT: Int, ROWS: Int, FORM: Int, K: Int
](
    y: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    h: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    x: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    whole_x: ImmPointer[UInt8, ImmUntrackedOrigin],
    whole_h: MutPointer[UInt8, MutUntrackedOrigin],
    pool_a: MutPointer[Scalar[W], MutUntrackedOrigin],
    pool_b: MutPointer[Scalar[W], MutUntrackedOrigin],
    scale_a: ImmPointer[Float32, ImmUntrackedOrigin],
    scale_b: ImmPointer[Float32, ImmUntrackedOrigin],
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
            var pool = (pool_a if STAGE == 0 else pool_b).unsafe_bitcast[UInt8]()
            var pieces = _matrix_bytes[W]((2 if STAGE == 0 else 1) * ffn * dim) // 16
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

    comptime WHOLE = W == DType.uint8 and (ROWS > 1 or FORM != Q4_0)
    # The blocks take turns at the slots in use; there are at most `turns` of them. `up` makes h from x with the first matrix; otherwise y from h with the second.
    var up_blocks = turns * (2 * ffn // _columns[W, ROWS]())
    var up = STAGE == 0 or (STAGE == 1 and block < up_blocks)
    comptime if STAGE == 1:
        if not up:
            block -= up_blocks
    # Many tokens: one expert after the other, so that the blocks at work share its weights and its rows in the GPU's cache.
    var tiles = (2 * ffn if up else dim) // _columns[W, ROWS]()
    comptime TOGETHER = W == DType.uint8 and ROWS > 1
    var turn = block // tiles if TOGETHER else block % turns
    var tile = block % tiles if TOGETHER else block // turns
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
    var ready = unsafe_stack_allocation[1 if WHOLE else ROWS * MOE_MAX_FFN, Float32, address_space=.shared]().unsafe_origin_cast[MutUntrackedOrigin]()
    if up:
        comptime if STAGE < 2:
            var matrix = pool_a.as_imm().unsafe_offset(slot * _matrix_bytes[W](2 * ffn * dim) // size_of[Scalar[W]]())
            comptime if WHOLE and ROWS > 1:
                var bytes = matrix.unsafe_bitcast[UInt8]()
                _product_tile[4, FORM, K, True, ACT](whole_h, whole_x, _rounded(dim), bytes, bytes.unsafe_offset(ffn * dim).unsafe_bitcast[Float16](), start, rows, tile, 2 * ffn, dim, scale_a.unsafe_offset(expert * 2 * ffn if FORM == MXFP4 else 0), order)
            elif WHOLE:
                _gemv_whole[FORM, K](h, whole_x, _rounded(dim), matrix.unsafe_bitcast[UInt8](), start, rows, tile, 2 * ffn, dim, scale_a.unsafe_offset(expert * 2 * ffn if FORM == MXFP4 else 0), order)
            elif W == DType.uint8:
                _gemv_block[ROWS, False, SHUFFLED=K](h, x, matrix, matrix.unsafe_offset(ffn * dim).unsafe_bitcast[Float16](), start, rows, tile, 2 * ffn, dim, ready, order)
            else:
                _gemv_block[ROWS, False, SHUFFLED=K](h, x, matrix, scale_a.unsafe_offset(expert * 2 * ffn), start, rows, tile, 2 * ffn, dim, ready, order)
    else:
        comptime if STAGE > 0:
            var matrix = pool_b.as_imm().unsafe_offset(slot * _matrix_bytes[W](dim * ffn) // size_of[Scalar[W]]())
            comptime if WHOLE and ROWS > 1:
                var bytes = matrix.unsafe_bitcast[UInt8]()
                _product_tile[4, FORM](y, whole_h.as_imm(), _rounded(ffn), bytes, bytes.unsafe_offset(dim * ffn // 2).unsafe_bitcast[Float16](), start, rows, tile, dim, ffn, scale_b.unsafe_offset(expert * dim if FORM == MXFP4 else 0), order)
            elif WHOLE:
                _gemv_whole[FORM](y, whole_h.as_imm(), _rounded(ffn), matrix.unsafe_bitcast[UInt8](), start, rows, tile, dim, ffn, scale_b.unsafe_offset(expert * dim if FORM == MXFP4 else 0), order)
            elif W == DType.uint8:
                _gemv_block[ROWS, True, ACT](y, h.as_imm(), matrix, matrix.unsafe_offset(dim * ffn // 2).unsafe_bitcast[Float16](), start, rows, tile, dim, ffn, ready, order)
            else:
                _gemv_block[ROWS, True, ACT](y, h.as_imm(), matrix, scale_b.unsafe_offset(expert * dim), start, rows, tile, dim, ffn, ready, order)


def _pool_bytes[
    T: Tensor
](pool: T, host: Some[Tensor], num_slots: Int, num_experts: Int) raises -> Int:
    """Checks one pool against its host copy and returns the bytes per expert."""
    comptime assert conforms_to(T, TileTensorable)
    comptime assert conforms_to(type_of(host), TileTensorable)
    comptime assert T.rank == 3 and type_of(host).rank == 3, "pool and host must be [slots or experts, out, in]"
    comptime assert T.dtype == type_of(host).dtype, "pool and host must have the same dtype"
    var p = pool.to_tile_tensor[T.dtype]()
    var h = host.to_tile_tensor[T.dtype]()
    var size = Int(p.dim[1]()) * Int(p.dim[2]()) * size_of[Scalar[T.dtype]]()
    if (
        Int(p.dim[0]()) != num_slots
        or Int(h.dim[0]()) != num_experts
        or Int(h.dim[1]()) != Int(p.dim[1]())
        or Int(h.dim[2]()) != Int(p.dim[2]())
    ):
        raise Error("expert_cache: pool and host shapes do not match")
    return size


@extensibility.register("expert_cache.moe")
struct ExpertCacheMoe:
    """Finds a slot for every expert in use and computes the experts' SwiGLU while the missing ones are copied.

    `x` holds the tokens. Each uses K experts, which makes K rows of work; `order` lists the rows by expert (row r is token r / K),
    and `starts` [experts + 1] says where each expert's begin. `y` is in that order.
    Takes as many passes as it needs when the experts do not all fit.
    `h`, `whole_x` and `whole_h` are working space: the first matrix's output, and both matrices' inputs in 8 bits, 5 / 4 bytes a number.
    Only 4-bit weights use the last two, and for more than 8 rows not `h`. The new experts' weights arrive in `pool_a` and `pool_b`.
    `scale_a` and `scale_b` are [experts, output rows]: scales for 8-bit weights, biases with MXFP4. They are not read otherwise.
    ACT is the activation and FORM the form of 4-bit weights, both as in numbers.mojo.
    With 4-bit weights the last dimension of the pools and hosts is in bytes, scales included: k * 9 / 16.
    """

    @staticmethod
    def execute[ACT: Int, FORM: Int, K: Int](
        y: Some[Output & Tensor],
        h: Some[Output & Tensor],
        whole_x: Some[Output & Tensor],
        whole_h: Some[Output & Tensor],
        x: Some[Input & Tensor],
        order: Some[Input & Tensor],
        starts: Some[Input & Tensor],
        state: Some[MutableInput & Tensor],
        pool_a: Some[MutableInput & Tensor],
        pool_b: Some[MutableInput & Tensor],
        host_a: Some[Input & Tensor],
        host_b: Some[Input & Tensor],
        scale_a: Some[Input & Tensor],
        scale_b: Some[Input & Tensor],
        layer: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(h), TileTensorable)
        comptime assert conforms_to(type_of(whole_x), TileTensorable)
        comptime assert conforms_to(type_of(whole_h), TileTensorable)
        comptime assert conforms_to(type_of(order), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(starts), TileTensorable)
        comptime assert conforms_to(type_of(state), TileTensorable)
        comptime assert conforms_to(type_of(pool_a), TileTensorable)
        comptime assert conforms_to(type_of(pool_b), TileTensorable)
        comptime assert conforms_to(type_of(host_a), TileTensorable)
        comptime assert conforms_to(type_of(host_b), TileTensorable)
        comptime assert conforms_to(type_of(scale_a), TileTensorable)
        comptime assert conforms_to(type_of(scale_b), TileTensorable)
        comptime D = type_of(x).dtype
        comptime W = type_of(pool_a).dtype
        comptime assert W == D or W == DType.int8 or W == DType.uint8, "the weights must be like x, 8-bit whole numbers, or packed 4-bit ones"
        var pa = pool_a.to_tile_tensor[W]()
        var pb = pool_b.to_tile_tensor[W]()
        var num_slots = Int(pa.dim[0]())
        var dim = Int(pa.dim[2]())
        var ffn = Int(pb.dim[2]())
        comptime if W == DType.uint8:
            dim = dim // 9 * 16
            ffn = ffn // 9 * 16
        var num_experts = Int(host_a.to_tile_tensor[W]().dim[0]())
        _ = _pool_bytes(pool_a, host_a, num_slots, num_experts)
        _ = _pool_bytes(pool_b, host_b, num_slots, num_experts)
        if Int(pa.dim[1]()) != 2 * ffn or Int(pb.dim[1]()) != dim:
            raise Error("expert_cache: the pools must be [slots, 2 * ffn, dim] and [slots, dim, ffn]")
        comptime assert W == DType.uint8 or FORM == Q4_0, "FORM is for 4-bit weights"
        if ffn > MOE_MAX_FFN and FORM == Q4_0:
            raise Error("expert_cache: ffn must be at most ", MOE_MAX_FFN)
        if dim % MOE_TILE != 0 or ffn % MOE_TILE != 0:
            raise Error("expert_cache: dim and ffn must be multiples of ", MOE_TILE)
        var sa = scale_a.to_tile_tensor[.float32]()
        var sb = scale_b.to_tile_tensor[.float32]()
        comptime if W == DType.int8 or FORM == MXFP4:
            if Int(sa.dim[0]()) != num_experts or Int(sa.dim[1]()) != 2 * ffn or Int(sb.dim[0]()) != num_experts or Int(sb.dim[1]()) != dim:
                raise Error("expert_cache: the scales or biases must be [experts, 2 * ffn] and [experts, dim]")
        var state_t = state.to_tile_tensor[.int32]()
        if Int(state_t.dim[1]()) != STATE_WIDTH or Int(layer) >= Int(state_t.dim[0]()):
            raise Error("expert_cache: bad state shape or layer")
        var starts_t = starts.to_tile_tensor[.uint32]()
        if Int(starts_t.dim[0]()) != num_experts + 1:
            raise Error("expert_cache: starts must be [experts + 1]")
        var state_row = state_t.unsafe_ptr().unsafe_offset(Int(layer) * STATE_WIDTH)
        var order_t = order.to_tile_tensor[.uint32]()
        var tokens = Int(x.to_tile_tensor[D]().dim[0]())
        var rows = Int(order_t.dim[0]())
        var most = min(num_experts, rows)  # no more experts in use than rows
        var turns = min(num_slots, most)
        var whole_x_t = whole_x.to_tile_tensor[.uint8]()
        var whole_h_t = whole_h.to_tile_tensor[.uint8]()
        if rows != tokens * K:
            raise Error("expert_cache: `order` must have K rows for each token")
        comptime if W == DType.uint8:
            var fits = Int(whole_x_t.dim[0]()) == tokens and Int(whole_x_t.dim[1]()) == _rounded(dim) and Int(whole_h_t.dim[0]()) == rows and Int(whole_h_t.dim[1]()) == _rounded(ffn)
            if dim % 64 != 0 or ffn % 64 != 0 or not fits:
                raise Error("expert_cache: 4-bit weights need multiples of 64, and working space of 5 / 4 bytes a number")
            if FORM == Q4_K and (dim % 256 != 0 or ffn % 256 != 0):
                raise Error("expert_cache: Q4_K weights come in blocks of 256")
        if Int(h.to_tile_tensor[D]().dim[0]()) < (min(rows, 8) if W == DType.uint8 else rows):
            raise Error("expert_cache: too little working space")

        def send[ROWS: Int]() raises {imm}:
            var up_blocks = turns * (2 * ffn // _columns[W, ROWS]())
            var down_blocks = turns * (dim // _columns[W, ROWS]())
            comptime for STAGE in range(3):
                comptime if FORM != Q4_0 and ROWS == 1 and STAGE > 0:  # what the step before made becomes the second matrix's input
                    _round[True, ACT](whole_h_t.unsafe_ptr(), h.to_tile_tensor[D]().unsafe_ptr().as_imm(), state_row.as_imm(), rows, ffn, _rounded(ffn), STAGE - 1, ctx)
                var host = (host_a.to_tile_tensor[W]().unsafe_ptr().as_imm().unsafe_bitcast[UInt8]().unsafe_origin_cast[ImmUntrackedOrigin]())
                comptime if STAGE == 1:
                    host = host_b.to_tile_tensor[W]().unsafe_ptr().as_imm().unsafe_bitcast[UInt8]().unsafe_origin_cast[ImmUntrackedOrigin]()
                var grid = MOE_COPY_BLOCKS + up_blocks
                comptime if STAGE == 1:
                    grid += down_blocks
                comptime if STAGE == 2:
                    grid = down_blocks
                ctx.enqueue_function[_moe_kernel[D, W, STAGE, ACT, ROWS, FORM, K]](
                    y.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    h.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    x.to_tile_tensor[D]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                    whole_x_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                    whole_h_t.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    pa.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    pb.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                    sa.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                    sb.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                    host,
                    state_row.as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                    order_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                    starts_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
                    Int32(turns),
                    Int32(dim),
                    Int32(ffn),
                    grid_dim=grid,
                    block_dim=MOE_THREADS,
                )

        comptime if W == DType.uint8:
            if most > 8 or FORM != Q4_0:
                _round[False, SILU](whole_x_t.unsafe_ptr(), x.to_tile_tensor[D]().unsafe_ptr().as_imm(), state_row.as_imm(), tokens, dim, _rounded(dim), 0, ctx)
        for turn in range((most + num_slots - 1) // num_slots):
            _resolve[PASSES=True](state_row, starts_t.unsafe_ptr().as_imm().unsafe_bitcast[Int32](), state_row, 0, num_experts, num_slots, ctx, turn)
            if most <= 8:  # one token
                send[1]()
            else:
                send[SHARED_ROWS]()
