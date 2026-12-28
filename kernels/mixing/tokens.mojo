"""`mixing.tokens`: mixes every token's numbers with those of the PAST tokens before it, and remembers the last ones for the next step (Inkling)."""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.utils import StaticTuple

from ..pointers import as_imm, as_mut, imm_ptr, mut_ptr

comptime THREADS = 128


@always_inline
def _before[
    X: DType, PAST: Int
](
    x: ImmPointer[Scalar[X], ImmUntrackedOrigin], memory: MutPointer[Float32, MutUntrackedOrigin], token: Int, j: Int, columns: Int, row: Int, begun: Bool
) -> Float32:
    """Number j of a token of this step, or of one before it: the last of those is -1."""
    if token >= 0:
        return x[unsafe_offset=token * columns + j].cast[DType.float32]()
    return memory[unsafe_offset=(PAST + token) * row + j] if begun else 0


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS)))
@__name(t"mixing_tokens_{X}_{PAST}_{MOVING}_{ADDED}")
def _tokens_kernel[
    X: DType, PAST: Int, MOVING: Bool, ADDED: Bool
](
    y: MutPointer[Float32, MutUntrackedOrigin],
    x: ImmPointer[Scalar[X], ImmUntrackedOrigin],
    memory: MutPointer[Float32, MutUntrackedOrigin],
    weight: ImmPointer[Float32, ImmUntrackedOrigin],
    start: ImmPointer[Int64, ImmUntrackedOrigin],
    added: ImmPointer[Float32, ImmUntrackedOrigin],
    tokens: Int32,
    dim_arg: Int32,
    columns_arg: Int32,
    head: Int32,
    row: Int32,
    keep: Int32,
):
    """A thread makes one number of one token; or with `keep`, looks after one number of the memory."""
    var dim = Int(dim_arg)
    var columns = Int(columns_arg)
    var work = Int(block_idx.x) * THREADS + Int(thread_idx.x)
    var token = work // dim
    var j = work % dim
    var begun = start[unsafe_offset=0] > 0
    var near = StaticTuple[Float32, PAST + 1](fill=0)  # the last one is the token's own
    if keep != 0:
        if token > 0:
            return
        token = Int(tokens) - 1
    elif token >= Int(tokens):
        return
    comptime for i in range(PAST + 1):
        near[i] = _before[X, PAST](x, memory, token - PAST + i, j, columns, Int(row), begun)
    if keep == 0:
        var sum = Float32(0)
        comptime for i in range(PAST + 1):
            var by = weight[unsafe_offset=j * (PAST + 1) + i]
            comptime if MOVING:
                by += x[unsafe_offset=token * columns + dim + j // Int(head) * (PAST + 1) + PAST - i].cast[DType.float32]()
            sum += near[i] * by
        comptime if ADDED:
            sum += added[unsafe_offset=token * dim + j]
        y[unsafe_offset=token * dim + j] = sum
    if keep != 0 or tokens == 1:
        comptime for i in range(PAST):
            memory[unsafe_offset=i * Int(row) + j] = near[i + 1]


@extensibility.register("mixing.tokens")
struct MixingTokens:
    """Of x [tokens, dim or more], in bfloat16 or float32, the first dim numbers are mixed. `weight` [dim, PAST + 1] multiplies the numbers of the PAST tokens before, then the token's own.

    MOVING: after its dim numbers a token has PAST + 1 more for every `head` numbers, its own first: they are added to `weight` for this token.
    `memory` [PAST * row]: the last tokens' numbers, those of this operation from place `at` of each row on. At `start` 0 they do not count.
    ADDED: `added` [tokens, dim] is added in the end, else it may be of any shape.
    """

    @staticmethod
    def execute[X: DType, PAST: Int, MOVING: Bool, ADDED: Bool](
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        memory: Some[MutableInput & Tensor],
        weight: Some[Input & Tensor],
        start: Some[Input & Tensor],
        added: Some[Input & Tensor],
        at: UInt32,
        head: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(memory), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(start), TileTensorable)
        comptime assert conforms_to(type_of(added), TileTensorable)
        var x_t = x.to_tile_tensor[X]()
        var memory_t = memory.to_tile_tensor[.float32]()
        var weight_t = weight.to_tile_tensor[.float32]()
        var tokens = Int(x_t.dim[0]())
        var columns = Int(x_t.dim[1]())
        var dim = Int(weight_t.dim[0]())
        var row = Int(memory_t.dim[0]()) // PAST
        var fits = Int(weight_t.dim[1]()) == PAST + 1 and Int(at) + dim <= row and columns >= dim
        comptime if MOVING:
            fits = fits and columns >= dim + dim // Int(head) * (PAST + 1)
        if not fits:
            raise Error("mixing.tokens: shapes do not fit")
        for keep in range(1 if tokens == 1 else 2):
            ctx.enqueue_function[_tokens_kernel[X, PAST, MOVING, ADDED]](
                mut_ptr[.float32](output),
                as_imm(x_t.unsafe_ptr()),
                as_mut(memory_t.unsafe_ptr()).unsafe_offset(Int(at)),
                as_imm(weight_t.unsafe_ptr()),
                imm_ptr[.int64](start),
                imm_ptr[.float32](added),
                Int32(tokens), Int32(dim), Int32(columns), Int32(Int(head)), Int32(row), Int32(keep),
                grid_dim=((dim if keep else tokens * dim) + THREADS - 1) // THREADS, block_dim=THREADS)
