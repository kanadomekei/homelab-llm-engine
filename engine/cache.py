"""The expert cache as Python sees it: the layout of its state, and memory in RAM that the GPU can read."""

import numpy as np
from max._core.driver import Usage
from max.driver import Buffer
from max.dtype import DType

# The layout of one layer's state row, as in gpu/state.mojo.
MAX_EXPERTS = 256
OWNER = 0  # one number for each slot: the expert it holds, plus one; 0 = empty
STAMP = MAX_EXPERTS
CLOCK = 2 * MAX_EXPERTS
MISSES = CLOCK + 1
OVERFLOW = CLOCK + 2
TOTAL_NEED = CLOCK + 3
TOTAL_MISS = CLOCK + 4
WIDTH = CLOCK + 8 + 4 * MAX_EXPERTS


def new_state(layers, full=0):
    """The state at the start. With `full`, slot e already holds expert e, for the first `full` experts."""
    state = np.zeros((layers, WIDTH), np.int32)
    state[:, OWNER : OWNER + full] = np.arange(full) + 1
    return state


_opened = {}


def pinned(dev, dtype, shape):
    """Host memory the GPU can read directly.

    MAX sizes its pinned pool from the first request: asking for 1.6 GB first grew past 10 GB.
    So the first request on each device is a small one, which keeps the pool at 1.4 GB.
    """
    if dev.id not in _opened:
        _opened[dev.id] = Buffer(DType.uint8, [1 << 20], device=dev, usage=Usage.STAGING)
    b = Buffer(dtype, shape, device=dev, usage=Usage.STAGING)
    assert b.pinned
    return b
