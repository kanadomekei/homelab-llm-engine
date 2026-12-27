"""`expert_cache.order`: sorts rows by the expert that each one is for.

A block of MAX_EXPERTS threads does all of it in one launch, which matters for a single token: MAX's own sorting takes many.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable
from max.gpu import MAX_THREADS_PER_BLOCK_METADATA, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.sync import barrier
from std.atomic import Atomic
from std.memory import unsafe_stack_allocation
from std.utils import StaticTuple

from ..pointers import as_imm, mut_ptr
from .state import MAX_EXPERTS


@__llvm_metadata(MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(MAX_EXPERTS)))
@__name("expert_cache_order")
def _order_kernel(
    order: MutPointer[UInt32, MutUntrackedOrigin],
    starts: MutPointer[UInt32, MutUntrackedOrigin],
    places: MutPointer[UInt32, MutUntrackedOrigin],
    index: ImmPointer[Int32, ImmUntrackedOrigin],
    rows_arg: Int32,
    experts_arg: Int32,
):
    # Thread t looks after expert t, and after the rows t, t + MAX_EXPERTS ...
    var t = Int(thread_idx.x)
    var rows = Int(rows_arg)
    var experts = Int(experts_arg)
    var count = unsafe_stack_allocation[MAX_EXPERTS, Int32, address_space=.shared]()
    var next = unsafe_stack_allocation[MAX_EXPERTS, Int32, address_space=.shared]()
    count[unsafe_offset=t] = 0
    barrier()

    # 1. How many rows each expert has.
    for r in range(t, rows, MAX_EXPERTS):
        _ = Atomic.fetch_add(count.unsafe_offset(Int(index[unsafe_offset=r])), Int32(1))
    barrier()

    # 2. Where they begin: after the rows of all experts with a smaller number. For a few rows, going through those is shorter.
    if t < experts:
        var first = Int32(0)
        if rows < t:
            for r in range(rows):
                first += Int32(Int(index[unsafe_offset=r]) < t)
        else:
            for j in range(t):
                first += count[unsafe_offset=j]
        next[unsafe_offset=t] = first
        starts[unsafe_offset=t] = UInt32(first)
    if t == 0:
        starts[unsafe_offset=experts] = UInt32(rows)
    barrier()

    # 3. Each row takes its expert's next place. Which of an expert's rows comes first is left to chance, and makes no difference.
    for r in range(t, rows, MAX_EXPERTS):
        var place = Atomic.fetch_add(next.unsafe_offset(Int(index[unsafe_offset=r])), Int32(1))
        order[unsafe_offset=Int(place)] = UInt32(r)
        places[unsafe_offset=r] = UInt32(place)


@extensibility.register("expert_cache.order")
struct ExpertCacheOrder:
    """`index` [rows] says which expert each row is for. `order` [rows] lists the rows by expert, `starts` [experts + 1] says where each
    expert's begin, and `places` [rows] where in `order` each row is."""

    @staticmethod
    def execute(
        order: Some[Output & Tensor],
        starts: Some[Output & Tensor],
        places: Some[Output & Tensor],
        index: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(order), TileTensorable)
        comptime assert conforms_to(type_of(starts), TileTensorable)
        comptime assert conforms_to(type_of(places), TileTensorable)
        comptime assert conforms_to(type_of(index), TileTensorable)
        var index_t = index.to_tile_tensor[.int32]()
        var rows = Int(index_t.dim[0]())
        var experts = Int(starts.to_tile_tensor[.uint32]().dim[0]()) - 1
        if experts > MAX_EXPERTS:
            raise Error("expert_cache.order: at most ", MAX_EXPERTS, " experts")
        ctx.enqueue_function[_order_kernel](
            mut_ptr[.uint32](order),
            mut_ptr[.uint32](starts),
            mut_ptr[.uint32](places),
            as_imm(index_t.unsafe_ptr()),
            Int32(rows),
            Int32(experts),
            grid_dim=1,
            block_dim=MAX_EXPERTS,
        )
