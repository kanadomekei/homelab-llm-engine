"""The parts of our operations that are written for one maker's GPUs. All other files take them from here, and are the same for all GPUs.

For now there is only nvidia/, for GPUs from the RTX 30 series on (sm_80: 8-bit products on the matrix units, and `ldmatrix`). Another maker
needs a folder with the same names, and here a choice between the two:

- `_product_tile`: TILE columns of a matrix product for up to TILE_ROWS tokens, by a block of TILE_THREADS threads.
- `_kernel`: attention, for many tokens or for a part of the positions of one, with `_threads` threads a block. `_join_kernel` joins these parts.

Single instructions, which also have a slower way that works everywhere, are in products/bytes.mojo. What has to be known besides, such as how much memory is free, is in engine/device/.
"""

from .nvidia.attention_tile import JOIN_THREADS, MANY_ROWS, MOST_BLOCKS, _join_kernel, _kernel, _threads
from .nvidia.product_tile import TILE, TILE_ROWS, TILE_THREADS, _product_tile
