"""What all of these checks need: arrays on the GPU and back, a graph out of some operations, and how far a result is off."""

import numpy as np
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, Graph, TensorValue

from models.graph.operations import (
    KERNELS,
)

FP8 = DType.float8_e4m3fn
I64 = DType.int64
chance = np.random.default_rng(1)
gpu = Accelerator()
session = InferenceSession(devices=[gpu])
failed = 0


def check(name, off, most):
    """`off`: how far the result is from the plain one, as a part of its size."""
    global failed
    ok = off < most  # not for NaN
    failed += not ok
    print(f"  {'OK  ' if ok else 'FAIL'} {name}   {off:.5f}", flush=True)


def away(ours, right):
    return float(np.linalg.norm(ours - right) / np.linalg.norm(right))


def compiled(inputs, build):
    """The operations that `build` calls, as something to run."""
    with Graph("operations", input_types=inputs, custom_extensions=KERNELS) as graph:
        values = [v.buffer if isinstance(t, BufferType) else v.tensor for t, v in zip(inputs, graph.inputs)]
        graph.output(*(TensorValue(y) for y in build(*values)))
    return session.load(graph)


def put(a):
    """An array on the GPU, its numbers in float32. NumPy has no bfloat16: the graphs round to that."""
    a = np.ascontiguousarray(a)
    return Buffer.from_numpy(a.astype(np.float32) if a.dtype == np.float64 else a).to(gpu)


def empty(dtype, shape):
    size = dtype.size_in_bytes
    return Buffer.from_numpy(np.zeros([*shape[:-1], shape[-1] * size], np.uint8)).to(gpu).view(dtype, shape)


def back(a):
    return np.array(a.to(CPU()).to_numpy())


def pieces(sizes):
    start = 0
    for n in sizes:
        yield slice(start, start + n), put(np.array([start], np.int64))
        start += n


def rms(x, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def turned(x, freq, places):
    """RoPE: the pairs (i, i + half) of the last axis. The first axis is that of `places`."""
    a, b = np.split(x, 2, axis=-1)
    angle = (places[:, None] * freq).reshape(len(places), *[1] * (x.ndim - 2), -1)
    return np.concatenate([a * np.cos(angle) - b * np.sin(angle), b * np.cos(angle) + a * np.sin(angle)], -1)
