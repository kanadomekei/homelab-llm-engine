"""Pieces of a layer that do not depend on the model, as MAX graph operations."""

from pathlib import Path

import numpy as np
from max.dtype import DType
from max.graph import DeviceRef, TensorType, ops
from max.nn._graph_ops import moe_create_indices

ROOT = Path(__file__).resolve().parents[1]
KERNELS = [ROOT / "engine/gpu"]  # the custom GPU operations a graph must list
BF, F16, F32, I8, U8 = DType.bfloat16, DType.float16, DType.float32, DType.int8, DType.uint8
GPU = DeviceRef.GPU()
WEIGHT = {8: I8, 16: BF}
SILU, GELU, CLAMPED = 0, 1, 2  # an expert's activation, as in gpu/numbers.mojo
Q4_0, MXFP4, Q4_K = 0, 1, 2  # the forms of 4-bit weights, as there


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
    out = [
        TensorType(BF, [x.shape[0], whole.shape[0]], GPU),
        TensorType(U8, [x.shape[0], rounded_size(int(x.shape[1]))], GPU),
    ]
    return ops.custom("expert_cache.linear", device=GPU, values=[x, whole, scale], out_types=out)[0].tensor


def linear_4(x, packed):
    """`linear` with 4-bit weights and their scales in one matrix (gguf.pack)."""
    unused = ops.constant(np.zeros((1, 1), np.float16), F16, device=GPU)
    out = [
        TensorType(BF, [x.shape[0], packed.shape[0]], GPU),
        TensorType(U8, [x.shape[0], rounded_size(int(x.shape[1]))], GPU),
    ]
    return ops.custom("expert_cache.linear", device=GPU, values=[x, packed, unused], out_types=out)[0].tensor


def dense_4(x, gate_up, down, act):
    """An MLP with a gate, with packed 4-bit weights: `gate_up` holds the gate's matrix above the other one."""
    n, dim, ffn = x.shape[0], int(x.shape[1]), int(gate_up.shape[0]) // 2
    return ops.custom(
        "expert_cache.dense",
        device=GPU,
        values=[x, gate_up, down],
        parameters={"ACT": act},
        out_types=[
            TensorType(BF, [n, dim], GPU),
            TensorType(BF, [1, 2 * ffn], GPU),
            TensorType(U8, [n, rounded_size(dim)], GPU),
            TensorType(U8, [n, rounded_size(ffn)], GPU),
        ],
    )[0].tensor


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


def store(kv, k, v, start, window=0):
    """Adds the new tokens' keys and values to the memory of the conversation. With a `window` it is used in a circle."""
    values = [kv, k, v, ops.reshape(start.to(GPU), [1]), number(int(window > 0))]
    ops.inplace_custom("attention.store", device=GPU, values=values)


def turn(qkv, kv, start, heads, freq, window=0, size=1, bias=None, norms=None, norm_values=True):
    """From the product with the attention's matrices, [tokens, all heads], to the queries [tokens, heads, head_dim].

    The keys and values go into the memory (see `store`). `bias` is added first. `norms` [2 * head_dim + 1]: the weights of the
    queries' and keys' RMS norm, and its epsilon; `norm_values`: the values get one without weights. Then queries and keys are turned by position as in `rope`.
    """
    d = 2 * len(freq)
    extra = bias if bias is not None else norms
    speed = ops.constant(np.append(freq, size).astype(np.float32), F32, device=GPU)
    return ops.inplace_custom(
        "attention.turn",
        device=GPU,
        values=[qkv, kv, extra, speed, ops.reshape(start.to(GPU), [1]), number(int(window > 0))],
        parameters={
            "HEAD": d,
            "BIASED": bias is not None,
            "NORMED": norms is not None,
            "VALUES": norm_values,
        },
        out_types=[TensorType(BF, [qkv.shape[0], heads, d], GPU)],
    )[0].tensor


def attend(q, kv, start, window=0, scaled=True, sinks=None):
    """Attention over the positions in use only (the last `window` of them, if given), read straight from the memory.

    With a window, the memory may be shorter than the conversation (see `store`).
    `sinks` [heads]: each head's score for looking at nothing.
    """
    (_, heads, d), kv_heads = q.shape, int(kv.shape[2])
    pieces = [128 // kv_heads * int(heads), int(d) + 2]  # for one token: the blocks' parts of the result
    return ops.inplace_custom(
        "attention.step" if sinks is None else "attention.step_with_sinks",
        device=GPU,
        values=[q, kv, ops.reshape(start.to(GPU), [1]), *([] if sinks is None else [sinks]), number(window)],
        parameters={"HEAD": int(d), "SHARE": int(heads) // kv_heads, "SCALED": scaled},
        out_types=[TensorType(BF, q.shape, GPU), TensorType(F32, pieces, GPU)],
    )[0].tensor


# Attention with a memory of fixed size

DELTA_HEADS, DELTA_KEYS, DELTA_HEAD = 32, 16, 128  # the sizes that gpu/delta.mojo is made for
DELTA_MIXED = (2 * DELTA_KEYS + DELTA_HEADS) * DELTA_HEAD  # a token's queries, keys and values
DELTA_IN = DELTA_MIXED + DELTA_HEADS * DELTA_HEAD + 2 * DELTA_HEADS
DELTA_MEMORY = (
    DELTA_HEADS * DELTA_HEAD**2 + 3 * DELTA_MIXED
)  # one matrix a head, and the last three tokens' numbers


def delta(x, memory, mix, extra, start):
    """Linear attention, from the product with the layer's first matrix to the input of its last one. See gpu/delta.mojo."""
    n = x.shape[0]
    return ops.inplace_custom(
        "delta.step",
        device=GPU,
        values=[x, memory, mix, extra, ops.reshape(start.to(GPU), [1])],
        out_types=[
            TensorType(BF, [n, DELTA_HEADS * DELTA_HEAD], GPU),
            TensorType(F32, [n, DELTA_MIXED + 2 * DELTA_HEADS], GPU),
        ],
    )[0].tensor


# Experts


def scale_shapes(c, bits):
    """The scales of a layer's two expert matrices. 16 bits need none, so they get one number each."""
    return [[c.experts, 2 * c.ffn], [c.experts, c.dim]] if bits == 8 else [[1, 1]] * 2


def moe_while_copying(x, weight, index, l, state, pools, hosts, scales, c, act=SILU, form=Q4_0):
    """The experts of layer `l`: computes with those already in VRAM while the missing ones arrive.

    `index` and `weight` [tokens, k] say which experts each token uses, and how much. `pools` are the two matrices' slots in
    VRAM, `hosts` all their experts in RAM. `act` is what goes between an expert's matrices. `form` is that of 4-bit weights.
    With MXFP4, `scales` are the two matrices' biases.
    """
    order, starts, restore, *_ = moe_create_indices(ops.reshape(index, [-1]), c.experts)
    tokens, rows, four = x.shape[0], order.shape[0], pools[0].dtype == U8
    space = lambda *shape: TensorType(U8, shape if four else [1, 1], GPU)
    y = ops.inplace_custom(
        "expert_cache.moe",
        device=GPU,
        values=[x, order, starts, state, *pools, *hosts, *scales, number(l)],
        parameters={"ACT": act, "FORM": form, "K": c.k},
        out_types=[
            TensorType(BF, [rows, c.dim], GPU),
            TensorType(BF, [8 if four else rows, 2 * c.ffn], GPU),
            space(tokens, rounded_size(c.dim)),
            space(rows, rounded_size(c.ffn)),
        ],
    )[0].tensor
    return ops.custom(
        "expert_cache.join",
        device=GPU,
        values=[y, restore, weight],
        parameters={"K": c.k},
        out_types=[TensorType(BF, x.shape, GPU)],
    )[0].tensor
