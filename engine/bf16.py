"""bfloat16 in NumPy, which has no such type: the numbers are kept as uint16, the upper half of a float32."""

import numpy as np


def to_bf16(a):
    """Cuts off the lower half: rounds toward zero."""
    return (np.ascontiguousarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def round_to_bf16(a):
    """Rounds to the nearest (ties to even)."""
    bits = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def from_bf16(u):
    """float32 with the same values."""
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32)
