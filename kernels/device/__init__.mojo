"""The parts of our operations that are written for one maker's GPUs. All other files take them from here, and are the same for all GPUs.

For now there is only nvidia/, for GPUs from the RTX 30 series on (sm_80: 8-bit products on the matrix units, and `ldmatrix`). Another maker
needs a folder beside it with the same names, and here a choice between the two:

- `_product_tile`: TILE columns of a matrix product for up to TILE_ROWS tokens, by a block of TILE_THREADS threads.
- `_kernel`: attention, for many tokens or for a part of the positions of a few (`_few_rows`), with `_threads` threads a block. `_join_kernel` joins these parts.
- `dp4a`: a single instruction, which also has a slower way that works everywhere.

All other files count on warps of 32 threads, as all these GPUs have: a thread's warp is its number // 32, and its place there % 32 (chosen, delta,
hold, turn, states, one_token, mixer). For GPUs that run another number of threads together, these have to change.

What has to be known besides, such as how much memory is free, is in engine/device/.
"""

from std.memory import bitcast
from std.sys.info import is_nvidia_gpu

from .nvidia.attention_tile import FEW_ROWS, JOIN_THREADS, MANY_ROWS, MOST_BLOCKS, _few_rows, _join_kernel, _kernel, _threads
from .nvidia.product_tile import TILE, TILE_ROWS, TILE_THREADS, _product_tile
from .nvidia.instructions import dp4a as nvidia_dp4a


@always_inline
def dp4a(a: UInt32, b: UInt32, sum: Int32) -> Int32:
    """Multiplies four pairs of signed 8-bit integers and adds them to `sum`."""
    comptime if is_nvidia_gpu():
        return nvidia_dp4a(a, b, sum)
    else:
        var pairs = bitcast[DType.int8, 4](a).cast[DType.int32]() * bitcast[DType.int8, 4](b).cast[DType.int32]()
        return sum + pairs.reduce_add()
