"""Pieces of a layer that do not depend on the model, as MAX graph operations."""
from pathlib import Path

import numpy as np
from max.dtype import DType
from max.graph import DeviceRef, TensorType, ops
from max.nn._graph_ops import moe_create_indices, moe_finalize

ROOT = Path(__file__).resolve().parents[1]
KERNELS = [ROOT / "engine/gpu"]                                # the custom GPU operations a graph must list
BF, F16, F32, GPU = DType.bfloat16, DType.float16, DType.float32, DeviceRef.GPU()
WEIGHT = {8: DType.int8, 16: BF}


def rms_norm(x, w, eps):
    x32 = x.cast(F32)
    return (x32 * ops.rsqrt(ops.mean(x32 * x32, axis=-1) + eps)).cast(x.dtype) * w


def linear(x, w):
    return x @ ops.transpose(w, 0, 1)


def linear_8(x, whole, scale):
    """`linear` with 8-bit weights and one scale for every 32 of them."""
    return ops.custom("expert_cache.linear", device=GPU, values=[x, whole, scale], out_types=[TensorType(BF, [x.shape[0], whole.shape[0]], GPU), TensorType(DType.uint8, [1, 1], GPU)])[0].tensor


def rounded(k): return k * 5 // 4                              # bytes of k values in 8 bits with their scales and sums, as in expert_cache.mojo


def linear_4(x, packed):
    """`linear` with 4-bit weights and their scales in one matrix (gguf.pack)."""
    return ops.custom("expert_cache.linear", device=GPU, values=[x, packed, ops.constant(np.zeros((1, 1), np.float16), F16, device=GPU)], out_types=[TensorType(BF, [x.shape[0], packed.shape[0]], GPU), TensorType(DType.uint8, [x.shape[0], rounded(int(x.shape[1]))], GPU)])[0].tensor


def rope_frequencies(theta, head_dim): return 1.0 / theta ** (np.arange(0, head_dim, 2) / head_dim)


def rope(x, pos, freq):                                        # x: [tokens, heads, head_dim], pairs are (i, i + half)
    half = len(freq); freq = ops.constant(freq.astype(np.float32), F32, device=GPU)
    angle = ops.unsqueeze(ops.outer(pos.cast(F32), freq), 1)
    cos, sin, x = ops.cos(angle), ops.sin(angle), x.cast(F32)
    a, b = x[:, :, :half], x[:, :, half:]
    return ops.concat([a * cos - b * sin, b * cos + a * sin], axis=-1).cast(BF)


def positions(start, n):
    """The new tokens' positions, and `start` as the kernels take it: one number in GPU memory."""
    start = ops.reshape(start.to(GPU), [1])
    return ops.range(0, ops.shape_to_tensor([n])[0], 1, out_dim=n, dtype=DType.int64, device=GPU) + start, start


def store(kv, k, v, start):
    """Adds the new tokens' keys and values to the cache."""
    ops.inplace_custom("attention.store", device=GPU, values=[kv, k, v, ops.reshape(start.to(GPU), [1])])


def attend(q, kv, start, window=0, scaled=True):
    """Attention over the positions in use only (the last `window` of them, if given), read straight from the cache."""
    return ops.inplace_custom("attention.step", device=GPU, values=[q, kv, ops.reshape(start.to(GPU), [1]), ops.constant(window, DType.uint32, device=DeviceRef.CPU())], parameters={"HEAD": int(q.shape[2]), "SCALED": scaled}, out_types=[TensorType(BF, q.shape, GPU)])[0].tensor


def scale_shapes(c, bits): return [[c.experts, 2 * c.ffn], [c.experts, c.dim]] if bits == 8 else [[1, 1]] * 2      # 16 bits need no scales


def moe_while_copying(x, weight, index, l, state, pools, hosts, scales, c, gelu=False):
    """`moe` for one layer that computes with the experts already in VRAM while the missing ones arrive."""
    order, starts, restore, *_ = moe_create_indices(ops.reshape(index, [-1]), c.experts)
    x = ops.gather(x, (order // c.k).cast(DType.int32), axis=0)
    y = ops.inplace_custom("expert_cache.moe", device=GPU, values=[x, starts, state, *pools, *hosts, *scales, ops.constant(l, DType.uint32, device=DeviceRef.CPU())], parameters={"GELU": gelu},
                           out_types=[TensorType(BF, x.shape, GPU), TensorType(BF, [x.shape[0], 2 * c.ffn], GPU),
                                      TensorType(DType.uint8, [x.shape[0], rounded(c.dim) + rounded(c.ffn)] if pools[0].dtype == DType.uint8 else [1, 1], GPU)])[0].tensor
    return moe_finalize(y, restore, weight, BF)
