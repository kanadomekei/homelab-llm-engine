"""`expert_cache.join`: adds up what a token's experts made, each times its weight."""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.utils import StaticTuple

comptime THREADS = 128
comptime WIDE = 4  # numbers a thread makes


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS)))
@__name(t"expert_cache_join_{K}")
def _join_experts[
    dtype: DType, K: Int
](
    total: MutPointer[Scalar[dtype], MutUntrackedOrigin],
    y: ImmPointer[Scalar[dtype], ImmUntrackedOrigin],
    places: ImmPointer[UInt32, ImmUntrackedOrigin],
    weight: ImmPointer[Float32, ImmUntrackedOrigin],
    tokens: Int32,
    dim: Int32,
):
    var at = (Int(block_idx.x) * THREADS + Int(thread_idx.x)) * WIDE
    var token = at // Int(dim)
    if token >= Int(tokens):
        return
    var column = at - token * Int(dim)
    var sum = SIMD[DType.float32, WIDE](0)
    comptime for j in range(K):
        var row = Int(places[unsafe_offset=token * K + j])
        var some = y.unsafe_offset(row * Int(dim) + column).unsafe_load[width=WIDE, alignment=8]()
        sum += some.cast[DType.float32]() * weight[unsafe_offset=token * K + j]
    total.unsafe_offset(at).unsafe_store[alignment=8](sum.cast[dtype]())


@extensibility.register("expert_cache.join")
struct ExpertCacheJoin:
    """`y` holds K rows for each token, in the experts' order; row j of token t is `y[places[t * K + j]]`. `weight` is [tokens, K].

    One pass over the rows where they are. Sorting them back first would take several times their memory.
    """

    @staticmethod
    def execute[K: Int](
        total: Some[Output & Tensor],
        y: Some[Input & Tensor],
        places: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(total), TileTensorable)
        comptime assert conforms_to(type_of(y), TileTensorable)
        comptime assert conforms_to(type_of(places), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime D = type_of(y).dtype
        var y_t = y.to_tile_tensor[D]()
        var places_t = places.to_tile_tensor[.uint32]()
        var weight_t = weight.to_tile_tensor[.float32]()
        var tokens = Int(weight_t.dim[0]())
        var dim = Int(y_t.dim[1]())
        if dim % WIDE != 0 or Int(weight_t.dim[1]()) != K or Int(y_t.dim[0]()) != tokens * K or Int(places_t.dim[0]()) != tokens * K:
            raise Error("expert_cache.join: shapes do not fit")
        ctx.enqueue_function[_join_experts[D, K]](
            total.to_tile_tensor[D]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            y_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            places_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            weight_t.unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            Int32(tokens), Int32(dim),
            grid_dim=(tokens * dim // WIDE + THREADS - 1) // THREADS, block_dim=THREADS)
