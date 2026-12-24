"""Times the model's parts with random weights: every expert is in VRAM, so there is no transfer and no disk.

Usage: parts.py MODEL VARIANT...    (only the config is read; variants: grouped, gemv, attention, route)
"""

import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[2])
import time

import numpy as np
from max.driver import Buffer
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

from engine.bf16 import to_bf16
from engine.engine import Runtime, to_host
from engine.layers import BF, F32, GPU, ROOT, linear, number, rms_norm
from engine.models.olmoe import Config, attention, layer_shapes, moe, new_kv, route

SLOTS, MAX_LEN, STEPS = 37, 512, 150
r = Runtime()
c = Config(sys.argv[1])
c.experts = SLOTS  # the router picks among the pool's experts


def matmul_in_pool(x, pool, starts, ids, stats):
    """grouped_matmul_ragged on a buffer. The normal op needs a tensor, and loading the pool as one copies all of it."""
    return ops.inplace_custom(
        "bench.matmul",
        device=GPU,
        values=[x, pool, starts, ids, stats],
        out_types=[TensorType(BF, [x.shape[0], pool.shape[1]], GPU)],
    )[0].tensor


def gemv_in_pool(x, pool, starts, ids, stats):
    """The same product by a kernel made for a few tokens per call: about twice as fast on this GPU. At most 8 tokens."""
    return ops.inplace_custom(
        "bench.gemv",
        device=GPU,
        values=[x, pool, starts, ids, number(8)],
        out_types=[TensorType(BF, [x.shape[0], pool.shape[1]], GPU)],
    )[0].tensor


def graph(variant):
    shapes = layer_shapes(c)
    gu, dn = [2 * c.ffn, c.dim], [c.dim, c.ffn]
    per = [
        BufferType(BF, [2, MAX_LEN, c.heads, c.head_dim], GPU),
        BufferType(BF, [SLOTS, *gu], GPU),
        BufferType(BF, [SLOTS, *dn], GPU),
        *(TensorType(BF, s, GPU) for s in shapes.values()),
    ]
    with Graph(
        "parts_" + variant,
        custom_extensions=[ROOT / "research/compute/kernels"],
        input_types=[
            TensorType(BF, ["tokens", c.dim], GPU),
            TensorType(DType.int64, [], DeviceRef.CPU()),
            TensorType(BF, [c.vocab, c.dim], GPU),
        ]
        + per * c.layers,
    ) as g:
        x, start, lm = (v.tensor for v in g.inputs[:3])
        n = x.shape[0]
        pos = ops.range(
            0, ops.shape_to_tensor([n])[0], 1, out_dim=n, dtype=DType.int64, device=GPU
        ) + start.to(GPU)
        for l in range(c.layers):
            kv, a, b, *rest = g.inputs[3 + l * len(per) : 3 + (l + 1) * len(per)]
            w = {k: v.tensor for k, v in zip(shapes, rest)}
            x = x + attention(rms_norm(x, w["input_layernorm"], c.eps), w, kv.buffer, start, pos, MAX_LEN, c)
            if variant == "attention":
                continue
            y = rms_norm(x, w["post_attention_layernorm"], c.eps)
            weight, index = route(y, w["mlp.gate"], c)
            if variant == "route":
                x = x + ops.sum(weight, axis=-1).cast(BF) * y
                continue
            x = x + moe(
                y, weight, index, a.buffer, b.buffer, c, gemv_in_pool if variant == "gemv" else matmul_in_pool
            )
        g.output(ops.argmax(linear(x, lm).cast(F32)[-1, :], axis=-1), x)
    return g


noise = np.random.default_rng(0)
base = to_bf16(noise.normal(0, 0.02, 1 << 24))


def rand(shape):
    n = int(np.prod(shape))
    at = int(noise.integers(0, 1 << 20))
    return r.put_bf16(np.resize(base[at:], n).reshape(shape))


lm = rand([c.vocab, c.dim])
inputs = [lm]
for l in range(c.layers):
    inputs += [
        new_kv(r, c, MAX_LEN),
        rand([SLOTS, 2 * c.ffn, c.dim]),
        rand([SLOTS, c.dim, c.ffn]),
        *(rand(s) for s in layer_shapes(c).values()),
    ]
xs = [rand([1, c.dim]) for _ in range(16)]
for v in sys.argv[2:]:
    t = time.time()
    m = r.load(graph(v))
    built = time.time() - t
    ms = []

    def step(i):
        return m.execute(xs[i % 16], Buffer.from_numpy(np.array(i, np.int64)), *inputs)

    for i in range(40):
        to_host(step(i)[0])
    for i in range(40, 40 + STEPS):
        t = time.perf_counter()
        to_host(step(i)[0])
        ms.append((time.perf_counter() - t) * 1e3)
    print(
        f"{v:10s} median {np.median(ms):6.2f} ms  p5 {np.percentile(ms, 5):6.2f}  p95 {np.percentile(ms, 95):6.2f}   (built in {built:.0f}s)",
        flush=True,
    )
