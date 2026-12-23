"""Small kernels for timing a round trip between the GPU queue and a CPU thread. For measurement only."""

import extensibility
from extensibility import Input, MutableInput, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.utils import StaticTuple

comptime THREADS = 256
comptime F = MutPointer[Float32, MutUntrackedOrigin]
comptime I = MutPointer[Int32, MutUntrackedOrigin]


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(THREADS)))
@__name("host_bench_copy")
def _copy_kernel(dst: F, src: F, n: Int32, add: Int32):
    var i = Int(block_idx.x) * THREADS + Int(thread_idx.x)
    if i < Int(n):
        var v = src.unsafe_load[width=1](i)
        if add == 1:
            v += dst.unsafe_load[width=1](i)
        dst.unsafe_store[width=1](i, v)


@__name("host_bench_ring")
def _ring_kernel(bell: I, value: Int32):
    if thread_idx.x == 0:
        bell.unsafe_store[width=1, volatile=True](0, value)


@__name("host_bench_wait")
def _wait_kernel(done: I, value: Int32, late: I):
    # Gives up after many reads, so that a dead CPU thread cannot hang the GPU.
    if thread_idx.x == 0:
        for _ in range(2000000):
            if done.unsafe_load[width=1, volatile=True](0) >= value:
                return
        late.unsafe_store[width=1, volatile=True](0, 1)


@__name("host_bench_burn")
def _burn_kernel(result: F, steps: Int32):
    var x = Float32(1) + Float32(Int(thread_idx.x))
    for _ in range(Int(steps)):
        x = x * 0.999999 + 0.5
    result.unsafe_store[width=1](Int(thread_idx.x), x)


@extensibility.register("host_bench.copy")
struct Copy:
    """Copies dst[row] = src[row], or += with add = 1. Either side may be pinned host memory."""

    @staticmethod
    def execute(dst: Some[MutableInput & Tensor], src: Some[MutableInput & Tensor], dst_row: UInt32, src_row: UInt32, add: UInt32, ctx: DeviceContext) raises:
        comptime assert conforms_to(type_of(dst), TileTensorable)
        comptime assert conforms_to(type_of(src), TileTensorable)
        var d = dst.to_tile_tensor[.float32]()
        var s = src.to_tile_tensor[.float32]()
        var n = Int(d.dim[1]())
        ctx.enqueue_function[_copy_kernel](
            d.unsafe_ptr().unsafe_offset(Int(dst_row) * n).unsafe_origin_cast[MutUntrackedOrigin](),
            s.unsafe_ptr().unsafe_offset(Int(src_row) * n).unsafe_origin_cast[MutUntrackedOrigin](),
            Int32(n), Int32(Int(add)), grid_dim=(n + THREADS - 1) // THREADS, block_dim=THREADS)


@extensibility.register("host_bench.ring")
struct Ring:
    @staticmethod
    def execute(bell: Some[MutableInput & Tensor], value: Some[MutableInput & Tensor], layer: UInt32, ctx: DeviceContext) raises:
        comptime assert conforms_to(type_of(bell), TileTensorable)
        comptime assert conforms_to(type_of(value), TileTensorable)
        var v = value.to_tile_tensor[.int32]().unsafe_ptr()[unsafe_offset=0] + Int32(Int(layer))
        ctx.enqueue_function[_ring_kernel](bell.to_tile_tensor[.int32]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), v, grid_dim=1, block_dim=1)


@extensibility.register("host_bench.wait")
struct Wait:
    @staticmethod
    def execute(bell: Some[MutableInput & Tensor], value: Some[MutableInput & Tensor], layer: UInt32, ctx: DeviceContext) raises:
        comptime assert conforms_to(type_of(bell), TileTensorable)
        comptime assert conforms_to(type_of(value), TileTensorable)
        var v = value.to_tile_tensor[.int32]().unsafe_ptr()[unsafe_offset=0] + Int32(Int(layer))
        var b = bell.to_tile_tensor[.int32]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        ctx.enqueue_function[_wait_kernel](b.unsafe_offset(16), v, b.unsafe_offset(32), grid_dim=1, block_dim=1)


@extensibility.register("host_bench.burn")
struct Burn:
    @staticmethod
    def execute(result: Some[MutableInput & Tensor], steps: Some[MutableInput & Tensor], ctx: DeviceContext) raises:
        comptime assert conforms_to(type_of(result), TileTensorable)
        comptime assert conforms_to(type_of(steps), TileTensorable)
        var s = steps.to_tile_tensor[.int32]().unsafe_ptr()[unsafe_offset=0]
        ctx.enqueue_function[_burn_kernel](result.to_tile_tensor[.float32]().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), s, grid_dim=1, block_dim=THREADS)
