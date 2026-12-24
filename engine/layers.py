"""Pieces of a layer that do not depend on the model, as MAX graph operations."""

from pathlib import Path

import numpy as np
from max.dtype import DType
from max.graph import DeviceRef, TensorType, ops
from max.nn._graph_ops import moe_create_indices, moe_finalize

ROOT = Path(__file__).resolve().parents[1]
KERNELS = [ROOT / "engine/gpu"]  # the custom GPU operations a graph must list
BF, F16, F32, I8, U8 = DType.bfloat16, DType.float16, DType.float32, DType.int8, DType.uint8
GPU = DeviceRef.GPU()
WEIGHT = {8: I8, 16: BF}
SILU, GELU, CLAMPED = 0, 1, 2  # an expert's activation, as in gpu/product.mojo


def number(value, dtype=DType.uint32):
    """A setting that the CPU passes to a custom operation."""
    return ops.constant(value, dtype, device=DeviceRef.CPU())


# Norms and products


def rms_norm(x, w, eps):
    x32 = x.cast(F32)
    return (x32 * ops.rsqrt(ops.mean(x32 * x32, axis=-1) + eps)).cast(x.dtype) * w


def linear(x, w):
    return x @ ops.transpose(w, 0, 1)


def linear_8(x, whole, scale):
    """`linear` with 8-bit weights and one scale for every 32 of them."""
    out = [TensorType(BF, [x.shape[0], whole.shape[0]], GPU), TensorType(U8, [1, 1], GPU)]
    return ops.custom("expert_cache.linear", device=GPU, values=[x, whole, scale], out_types=out)[0].tensor


def linear_4(x, packed):
    """`linear` with 4-bit weights and their scales in one matrix (gguf.pack)."""
    unused = ops.constant(np.zeros((1, 1), np.float16), F16, device=GPU)
    out = [
        TensorType(BF, [x.shape[0], packed.shape[0]], GPU),
        TensorType(U8, [x.shape[0], rounded_size(int(x.shape[1]))], GPU),
    ]
    return ops.custom("expert_cache.linear", device=GPU, values=[x, packed, unused], out_types=out)[0].tensor


def rounded_size(k):
    """Bytes of k values in 8 bits with their scales and sums, as `_rounded` in gpu/product.mojo."""
    return k * 5 // 4


# Attention


def rope_frequencies(theta, head_dim):
    return 1.0 / theta ** (np.arange(0, head_dim, 2) / head_dim)


def rope(x, pos, freq, size=1):
    """Turns the pairs (i, i + half) of x [tokens, heads, head_dim] by an angle that grows with the position. `size` stretches them too."""
    half = len(freq)
    freq = ops.constant(freq.astype(np.float32), F32, device=GPU)
    angle = ops.unsqueeze(ops.outer(pos.cast(F32), freq), 1)
    cos, sin, x = ops.cos(angle), ops.sin(angle), x.cast(F32)
    a, b = x[:, :, :half], x[:, :, half:]
    turned = ops.concat([a * cos - b * sin, b * cos + a * sin], axis=-1)
    return (turned if size == 1 else turned * size).cast(BF)


def positions(start, n):
    """The new tokens' positions, and `start` as the kernels take it: one number in GPU memory."""
    start = ops.reshape(start.to(GPU), [1])
    count = ops.range(0, ops.shape_to_tensor([n])[0], 1, out_dim=n, dtype=DType.int64, device=GPU)
    return count + start, start


def store(kv, k, v, start):
    """Adds the new tokens' keys and values to the memory of the conversation."""
    ops.inplace_custom("attention.store", device=GPU, values=[kv, k, v, ops.reshape(start.to(GPU), [1])])


def attend(q, kv, start, window=0, scaled=True, sinks=None):
    """Attention over the positions in use only (the last `window` of them, if given), read straight from the memory.

    `sinks` [heads]: each head's score for looking at nothing.
    """
    return ops.inplace_custom(
        "attention.step" if sinks is None else "attention.step_with_sinks",
        device=GPU,
        values=[q, kv, ops.reshape(start.to(GPU), [1]), *([] if sinks is None else [sinks]), number(window)],
        parameters={"HEAD": int(q.shape[2]), "SCALED": scaled},
        out_types=[TensorType(BF, q.shape, GPU)],
    )[0].tensor


# Experts


def scale_shapes(c, bits):
    """The scales of a layer's two expert matrices. 16 bits need none, so they get one number each."""
    return [[c.experts, 2 * c.ffn], [c.experts, c.dim]] if bits == 8 else [[1, 1]] * 2


def moe_while_copying(x, weight, index, l, state, pools, hosts, scales, c, act=SILU, mx=False):
    """The experts of layer `l`: computes with those already in VRAM while the missing ones arrive.

    `index` and `weight` [tokens, k] say which experts each token uses, and how much. `pools` are the two matrices' slots in
    VRAM, `hosts` all their experts in RAM. `act` is what goes between an expert's matrices. With `mx` the 4-bit weights are MXFP4
    (gguf.pack_mx), and `scales` are the two matrices' biases.
    """
    order, starts, restore, *_ = moe_create_indices(ops.reshape(index, [-1]), c.experts)
    x = ops.gather(x, (order // c.k).cast(DType.int32), axis=0)
    rows = x.shape[0]
    space = [rows, rounded_size(c.dim) + rounded_size(c.ffn)] if pools[0].dtype == U8 else [1, 1]
    y = ops.inplace_custom(
        "expert_cache.moe",
        device=GPU,
        values=[x, starts, state, *pools, *hosts, *scales, number(l)],
        parameters={"ACT": act, "MX": mx},
        out_types=[
            TensorType(BF, x.shape, GPU),
            TensorType(BF, [rows, 2 * c.ffn], GPU),
            TensorType(U8, space, GPU),
        ],
    )[0].tensor
    return moe_finalize(y, restore, weight, BF)
