"""The matrix product for many tokens alone, with random weights: how many multiplications a second.

Usage: ./run.sh benchmarks/products.py [rows ...]
"""

import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np
from max.dtype import DType
from max.graph import Graph, TensorType, ops

from engine.engine import Runtime, to_host
from engine.layers import BF, F16, GPU, I8, KERNELS, U8, linear_4, linear_8

N, K, LAYERS = 6144, 2880, 6
r = Runtime()
rng = np.random.default_rng(0)


def graph(bits):
    """Several products one after the other, so that the weights are not simply left in the GPU's cache."""
    weight = TensorType(U8, [N, K * 9 // 16], GPU) if bits == 4 else TensorType(I8, [N, K], GPU)
    types = [TensorType(BF, ["tokens", K], GPU), TensorType(F16, [N, K // 32], GPU), *[weight] * LAYERS]
    with Graph(f"products_{bits}", input_types=types, custom_extensions=KERNELS) as g:
        x, scale, *weights = (v.tensor for v in g.inputs)
        out = [linear_4(x, w) if bits == 4 else linear_8(x, w, scale) for w in weights]
        g.output(*(ops.max(y.cast(DType.float32), axis=0)[0, :8] for y in out))
    return r.load(g)


for bits in (4, 8):
    model = graph(bits)
    if bits == 4:
        whole = np.concatenate(
            [
                rng.integers(0, 256, (N * K // 2,), np.uint8),
                np.full(N * K // 32, 1e-2, np.float16).view(np.uint8),
            ]
        ).reshape(N, -1)
    else:
        whole = rng.integers(-127, 128, (N, K), np.int8)
    weights = [r.put(whole) for _ in range(LAYERS)]
    scale = r.put(np.full((N, K // 32), 1e-2, np.float16))
    for rows in map(int, sys.argv[1:] or (64, 256, 2048)):
        x = r.put_bf16(rng.integers(0x3E00, 0x4000, (rows, K), np.uint16))
        times = []
        for _ in range(12):
            t = time.perf_counter()
            for _ in range(4):
                out = model.execute(x, scale, *weights)
            to_host(out[-1])
            times.append((time.perf_counter() - t) / 4 / LAYERS)
        ms = np.median(times[2:]) * 1e3
        print(
            f"{bits} bits, {rows:5d} rows: {ms:.3f} ms, {rows * N * K / ms / 1e9:.1f} T multiplications a second",
            flush=True,
        )
