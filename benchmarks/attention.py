"""Attention alone, with random numbers, at several lengths of the conversation: many new tokens, and one.

Usage: ./run.sh benchmarks/attention.py [gpt-oss|gemma-near|gemma-far]
"""

import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np
from max.driver import Buffer
from max.dtype import DType
from max.graph import BufferType, Graph, TensorType

from engine.engine import Runtime, to_host
from engine.layers import BF, F32, GPU, KERNELS, attend

HELD, LAYERS = 16384, 4
KINDS = {"gpt-oss": (64, 8, 64, 0), "gemma-near": (16, 8, 256, 1024), "gemma-far": (16, 2, 512, 0)}
r = Runtime()
rng = np.random.default_rng(0)
for kind in sys.argv[1:] or KINDS:
    heads, kv_heads, d, window = KINDS[kind]
    types = [
        TensorType(BF, ["tokens", heads, d], GPU),
        BufferType(BF, [2, HELD, kv_heads, d], GPU),
        TensorType(DType.int64, [1], GPU),
    ]
    with Graph("attention", custom_extensions=KERNELS, input_types=types) as g:
        q, kv, start = g.inputs
        out = [attend(q.tensor, kv.buffer, start.tensor, window) for _ in range(LAYERS)]
        g.output(*(y[0, 0, 0].cast(F32) for y in out))
    model = r.load(g)
    kv = Buffer(BF, [2, HELD, kv_heads, d], device=r.dev)
    kv.inplace_copy_from(r.put_bf16(rng.integers(0x3C00, 0x3E00, kv.shape, np.uint16)))
    for n in (2048, 1):
        q = r.put_bf16(rng.integers(0x3C00, 0x3E00, (n, heads, d), np.uint16))
        for start in (2000, 14000):
            at, times = r.put(np.array([start])), []
            for _ in range(12):
                t = time.perf_counter()
                to_host(model.execute(q, kv, at)[0])
                times.append((time.perf_counter() - t) / LAYERS)
            ms = np.median(times[2:]) * 1e3
            seen = min(window or HELD, start + (n + 1) / 2)
            work = 2 * n * heads * d * seen / ms / 1e9
            print(
                f"{kind}, {n} tokens after {start}: {ms:.3f} ms a layer, {work:.1f} T multiplications a second",
                flush=True,
            )
