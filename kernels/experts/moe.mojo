"""`expert_cache.moe`: one layer's experts, computed while the missing ones are copied into VRAM. What the engine uses.

All expert weights live in pinned host memory. The GPU holds a pool with fewer slots per layer.
One layer's experts are two matrices, each with its own pool. Their weights are in one of the forms of
shared/forms/. Weights and scales are copied together.

The CPU never waits for the GPU. If a call needs more distinct experts than there are slots, it works in passes: first the
experts already in VRAM and as many new ones as fit, then the rest in their place.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor
from extensibility.workspace import Workspace
from max.gpu.host import DeviceContext
from std.sys import size_of

from ..pointers import as_imm, imm_ptr, mut_ptr, side_by_side, size, ws_mut
from ..products.numbers import Activation, ActivationOf, _rounded, known_activation
from ..products.one_token import MOE_MAX_FFN, MOE_THREADS, _round
from .lookup import _resolve
from .moe_steps import Columns, MOE_COPY_BLOCKS, _moe_kernel
from shared.cache_state import *
from shared.forms import ADDED, FormOf, TIMES, Weights, _packed

comptime FEW = 8  # up to so many rows of work, each block works for one expert alone: that is faster for a single token


def _check_pool(pool: Some[Tensor], host: Some[Tensor], num_slots: Int, num_experts: Int) raises:
    """Whether a pool and its copy in RAM hold experts of the same size."""
    comptime assert type_of(pool).rank == 3 and type_of(host).rank == 3, "pool and host must be [slots or experts, out, bytes]"
    comptime assert type_of(pool).dtype == .uint8 and type_of(host).dtype == .uint8, "the experts must be packed weights"
    if size[0](pool) != num_slots or size[0](host) != num_experts or size[1](host) != size[1](pool) or size[2](host) != size[2](pool):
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
    `bias_a` and `bias_b` are [experts, output rows], for the forms with ADDED, or [experts, 1], for those with TIMES. They are
    not read otherwise.
    ACT is the name of the activation, from products/numbers.mojo, and FORM that of the form of the weights, from shared/forms/.
    DIM and FFN are the sizes of an expert: known when the graph is made, so that each model gets kernels for its own, which is faster.
    The last dimension of the pools and hosts is in bytes, scales included: k * 9 / 16, or k * 17 / 16 with 8 bits.
    """

    @staticmethod
    def workspace_size[ACT: StaticString, FORM: StaticString, K: Int, DIM: Int, FFN: Int](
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
        var tokens = size[0](x)
        var rows = size[0](order)
        return _pieces[type_of(x).dtype](tokens, rows, DIM, FFN)[2]

    @staticmethod
    def execute[ACT: StaticString, FORM: StaticString, K: Int, DIM: Int, FFN: Int](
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
        comptime D = type_of(x).dtype
        comptime assert known_activation(ACT), "there is no such activation"
        comptime Form: Weights = FormOf[FORM]
        comptime Act: Activation = ActivationOf[ACT]
        var num_slots = size[0](pool_a)
        var num_experts = size[0](host_a)
        _check_pool(pool_a, host_a, num_slots, num_experts)
        _check_pool(pool_b, host_b, num_slots, num_experts)
        if size[1](pool_a) != 2 * FFN or size[2](pool_a) != _packed(DIM, Form.BITS) or size[1](pool_b) != DIM or size[2](pool_b) != _packed(FFN, Form.BITS):
            raise Error("expert_cache: the pools must be [slots, 2 * FFN, DIM] and [slots, DIM, FFN]")
        comptime assert DIM % Form.BLOCK == 0 and FFN % Form.BLOCK == 0, "expert_cache: this form of weights needs other sizes"
        comptime assert not Form.FLOATS or FFN <= MOE_MAX_FFN, "expert_cache: FFN is too large"
        comptime if Form.BESIDE == ADDED:
            if size[0](bias_a) != num_experts or size[1](bias_a) != 2 * FFN or size[0](bias_b) != num_experts or size[1](bias_b) != DIM:
                raise Error("expert_cache: the biases must be [experts, 2 * FFN] and [experts, DIM]")
        comptime if Form.BESIDE == TIMES:
            if size[0](bias_a) != num_experts or size[1](bias_a) != 1 or size[0](bias_b) != num_experts or size[1](bias_b) != 1:
                raise Error("expert_cache: there must be one number for each expert")
        if size[1](state) != STATE_WIDTH or Int(layer) >= size[0](state):
            raise Error("expert_cache: bad state shape or layer")
        if size[0](starts) != num_experts + 1:
            raise Error("expert_cache: starts must be [experts + 1]")
        var state_row = mut_ptr[.int32](state).unsafe_offset(Int(layer) * STATE_WIDTH)
        var new = state_row.unsafe_offset(MISSES).as_imm()  # how many experts a pass brings
        var tokens = size[0](x)
        var rows = size[0](order)
        var most = min(num_experts, rows)  # no more experts in use than rows
        var turns = min(num_slots, most)
        if rows != tokens * K:
            raise Error("expert_cache: `order` must have K rows for each token")
        var off_wx, off_wh, total = _pieces[D](tokens, rows, DIM, FFN)
        var h_p = ws_mut[D](ws, total, 0)
        var whole_x_p = ws_mut[.uint8](ws, total, off_wx)
        var whole_h_p = ws_mut[.uint8](ws, total, off_wh)

        def send[MANY: Bool]() raises {imm}:
            var up_blocks = turns * (2 * FFN // Columns[MANY])
            var down_blocks = turns * (DIM // Columns[MANY])
            comptime for STAGE in range(3):
                comptime if not Form.FLOATS and not MANY and STAGE > 0:  # what the step before made becomes the second matrix's input; without new experts the last step made nothing
                    _round[FFN, True, Act](whole_h_p, h_p.as_imm(), new, rows, STAGE == 2, ctx)
                var host = imm_ptr[.uint8](host_a)
                comptime if STAGE == 1:
                    host = imm_ptr[.uint8](host_b)
                var grid = MOE_COPY_BLOCKS + up_blocks
                comptime if STAGE == 1:
                    grid += down_blocks
                comptime if STAGE == 2:
                    grid = down_blocks
                ctx.enqueue_function[_moe_kernel[D, STAGE, Act, MANY, Form, K, DIM, FFN]](
                    mut_ptr[D](y),
                    h_p,
                    imm_ptr[D](x),
                    whole_x_p.as_imm(),
                    whole_h_p,
                    mut_ptr[.uint8](pool_a),
                    mut_ptr[.uint8](pool_b),
                    imm_ptr[.float32](bias_a),
                    imm_ptr[.float32](bias_b),
                    host,
                    as_imm(state_row),
                    imm_ptr[.uint32](order),
                    imm_ptr[.uint32](starts),
                    Int32(turns),
                    grid_dim=grid,
                    block_dim=MOE_THREADS,
                )

        # Not by how many experts there are: eight could share the work of many tokens, for which `h` has no room
        var few = rows <= FEW
        if not few or not Form.FLOATS:
            _round[DIM](whole_x_p, imm_ptr[D](x), new, tokens, False, ctx)
        for turn in range((most + num_slots - 1) // num_slots):
            _resolve(imm_ptr[.uint32](starts).unsafe_bitcast[Int32](), state_row, num_experts, num_slots, tokens, ctx, turn)
            if few:
                send[False]()
            else:
                send[True]()
