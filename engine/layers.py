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
    """`linear` with 8-bit weights and one scale for every 32 of them, for at most 8 tokens."""
    return ops.custom("expert_cache.linear", device=GPU, values=[x, whole, scale], out_types=[TensorType(BF, [x.shape[0], whole.shape[0]], GPU)])[0].tensor


def rope(x, pos, c):                                           # x: [tokens, heads, head_dim], pairs are (i, i + half)
    half = c.head_dim // 2
    freq = ops.constant((1.0 / c.theta ** (np.arange(0, c.head_dim, 2) / c.head_dim)).astype(np.float32), F32, device=GPU)
    angle = ops.unsqueeze(ops.outer(pos.cast(F32), freq), 1)
    cos, sin, x = ops.cos(angle), ops.sin(angle), x.cast(F32)
    a, b = x[:, :, :half], x[:, :, half:]
    return ops.concat([a * cos - b * sin, b * cos + a * sin], axis=-1).cast(BF)


def attend(q, kv, start):
    """Attention over the positions in use only, read straight from the cache."""
    return ops.inplace_custom("attention.step", device=GPU, values=[q, kv, start.cast(DType.uint32)], out_types=[TensorType(BF, q.shape, GPU)])[0].tensor


def scale_shapes(c, bits): return [[c.experts, 2 * c.ffn], [c.experts, c.dim]] if bits == 8 else [[1, 1]] * 2      # 16 bits need no scales


def moe_while_copying(x, weight, index, l, state, pools, hosts, scales, c, gelu=False):
    """`moe` for one layer that computes with the experts already in VRAM while the missing ones arrive."""
    cpu, slots = DeviceRef.CPU(), int(pools[0].shape[0]); u32 = lambda v: ops.constant(v, DType.uint32, device=cpu)
    slot = ops.inplace_custom("expert_cache.resolve", device=GPU, values=[index, state, u32(l), u32(c.experts), u32(slots)],
                              out_types=[TensorType(DType.int32, index.shape, GPU)])[0].tensor
    order, starts, restore, *_ = moe_create_indices(ops.reshape(slot, [-1]), slots)
    x = ops.gather(x, (order // c.k).cast(DType.int32), axis=0)
    y = ops.inplace_custom("expert_cache.moe", device=GPU, values=[x, starts, state, *pools, *hosts, *scales, u32(l)], parameters={"GELU": gelu},
                           out_types=[TensorType(BF, x.shape, GPU), TensorType(BF, [x.shape[0], 2 * c.ffn], GPU)])[0].tensor
    return moe_finalize(y, restore, weight, BF)
