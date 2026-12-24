"""The same test as int4_tensor_cores.mojo for the product of this engine (expert_cache.linear). Run: ./run.sh research/compute/int4_ours.py"""

import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[2])
import numpy as np
from max.driver import DeviceEvent
from max.graph import Graph, TensorType

from engine.bf16 import from_bf16, to_bf16
from engine.engine import Runtime, to_host
from engine.gguf import pack, split, unpack
from engine.layers import BF, GPU, KERNELS, U8, linear_4
from support.checks import relative_error

K, N = 2816, 8192
r = Runtime()
rng = np.random.default_rng(0)
scales = rng.uniform(0.005, 0.02, (N, K // 32, 1)).astype(np.float16).view(np.uint8)
raw = np.concatenate([scales, rng.integers(0, 256, (N, K // 32, 16), np.uint8)], -1).reshape(
    N, -1
)  # as in GGUF
weights = unpack(*split(raw))


def gpu_milliseconds(model, *inputs):
    """How long the GPU works, by its own clock."""
    events = [DeviceEvent(r.dev, enable_timing=True) for _ in range(2)]
    r.dev.default_queue.record_event(events[0])
    out = model.execute(*inputs)
    r.dev.default_queue.record_event(events[1])
    events[1].synchronize()
    return events[0].elapsed_time(events[1]), out


for rows in (512, 1):
    types = [TensorType(BF, (rows, K), GPU), TensorType(U8, raw.shape, GPU)]
    with Graph(f"ours_{rows}", input_types=types, custom_extensions=KERNELS) as g:
        g.output(linear_4(*(i.tensor for i in g.inputs)))
    model = r.load(g)
    x = to_bf16(rng.standard_normal((rows, K)))
    inputs = r.put_bf16(x), r.put(pack(raw))
    runs = [gpu_milliseconds(model, *inputs) for _ in range(43)]
    ms = [t for t, _ in runs[3:]]
    error = relative_error(to_host(runs[-1][1][0])[:, :64], from_bf16(x) @ weights[:64].T)
    print(f"rows {rows}: {np.median(ms):.3f} ms, least {min(ms):.3f}, relative error {error:.2%}", flush=True)
