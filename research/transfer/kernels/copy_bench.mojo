"""The copy kernel of expert_cache.mojo with a free number of blocks, for timing only."""

import extensibility
from extensibility import Input, MutableInput, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from std.utils import StaticTuple

# Must match the state row in engine/gpu/expert_cache.mojo and engine/cache.py.
comptime MISSES = 257
comptime MISS_SLOT = 264
comptime MISS_EXPERT = 392
comptime STATE_WIDTH = 520


comptime THREADS = 256


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS)))
@__name("copy_bench")
def _kernel(
    pool: MutPointer[UInt8, MutUntrackedOrigin],
    host: ImmPointer[UInt8, ImmUntrackedOrigin],
    state: ImmPointer[Int32, ImmUntrackedOrigin],
    pieces_arg: Int64,
):
    var pieces = Int(pieces_arg)
    var total = Int(state[unsafe_offset=MISSES]) * pieces
    var piece = Int(block_idx.x) * THREADS + Int(thread_idx.x)
    while piece < total:
        var m = piece // pieces
        var at = 16 * (piece - m * pieces)
        var slot = Int(state[unsafe_offset=MISS_SLOT + m])
        var expert = Int(state[unsafe_offset=MISS_EXPERT + m])
        var data = host.unsafe_offset(expert * 16 * pieces + at).unsafe_load[width=16, alignment=16]()
        pool.unsafe_offset(slot * 16 * pieces + at).unsafe_store[width=16, alignment=16](0, data)
        piece += Int(grid_dim.x) * THREADS


@extensibility.register("copy_bench.copy")
struct CopyBench:
    @staticmethod
    def execute(
        state: Some[MutableInput & Tensor],
        pool: Some[MutableInput & Tensor],
        host: Some[Input & Tensor],
        row: UInt32,
        grid: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(state), TileTensorable)
        comptime assert conforms_to(type_of(pool), TileTensorable)
        comptime assert conforms_to(type_of(host), TileTensorable)
        var p = pool.to_tile_tensor[.uint8]()
        var pieces = Int64(Int(p.dim[1]()) // 16)
        ctx.enqueue_function[_kernel](
            p.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            host.to_tile_tensor[.uint8]().unsafe_ptr().as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            state.to_tile_tensor[.int32]().unsafe_ptr().unsafe_offset(Int(row) * STATE_WIDTH).as_imm().unsafe_origin_cast[ImmUntrackedOrigin](),
            pieces,
            grid_dim=Int(grid),
            block_dim=THREADS,
        )
