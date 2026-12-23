"""Python side of the expert cache: buffers, the graph, and a plain reference model."""
from pathlib import Path

import numpy as np
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops
from max._core.driver import Usage

# The layout of one layer's state row, as in kernels/expert_cache.mojo.
MAX_EXPERTS = 128
OWNER, STAMP, CLOCK = 0, MAX_EXPERTS, 2 * MAX_EXPERTS; MISSES, OVERFLOW, TOTAL_NEED, TOTAL_MISS = (CLOCK + i for i in (1, 2, 3, 4)); WIDTH = CLOCK + 8 + 2 * MAX_EXPERTS


def pinned(dev, dtype, shape):
    """Host memory the GPU can read directly.

    MAX sizes its pinned pool from the first request: asking for 1.6 GB first grew past 10 GB.
    So the first request on each device is a small one, which keeps the pool at 1.4 GB.
    """
    if dev.id not in _opened: _opened[dev.id] = Buffer(DType.uint8, [1 << 20], device=dev, usage=Usage.STAGING)
    b = Buffer(dtype, shape, device=dev, usage=Usage.STAGING); assert b.pinned
    return b


_opened = {}


class ExpertCache:
    """`fetch(experts[tokens, layers, k])` returns the slots, after filling the pool."""

    def __init__(self, layers, experts, slots, size, k=8):
        self.dev = Accelerator()
        self.shape = layers, experts, slots, size
        self.host = pinned(self.dev, DType.uint8, [layers, experts, size])
        self.host_np = self.host.to_numpy()                    # a view: writes land in pinned memory
        self.pool = Buffer(DType.uint8, [layers, slots, size], device=self.dev)
        self.state = Buffer.from_numpy(np.zeros((layers, WIDTH), np.int32)).to(self.dev)
        g = DeviceRef.GPU()
        with Graph("expert_cache", custom_extensions=[Path(__file__).parent / "kernels"], input_types=[
                TensorType(DType.int32, ["tokens", layers, k], g), BufferType(DType.int32, [layers, WIDTH], g),
                BufferType(DType.uint8, [layers, slots, size], g), TensorType(DType.uint8, [layers, experts, size], DeviceRef.CPU())]) as graph:  # MAX takes pinned memory only as a CPU input
            x, state, pool, host = graph.inputs
            out = []
            for l in range(layers):
                e = x.tensor[:, l, :]
                out.append(ops.inplace_custom(
                    "expert_cache.fetch", device=g,
                    values=[e, state.buffer, pool.buffer, host.tensor,
                            ops.constant(l, DType.uint32, device=DeviceRef.CPU())],
                    out_types=[TensorType(DType.int32, e.shape, g)])[0].tensor)
            graph.output(ops.stack(out, axis=1))
        session = InferenceSession(devices=[self.dev])
        self.model = session.init(session.compile(graph))

    def fetch_device(self, x):
        return self.model.execute(x, self.state, self.pool, self.host)[0]

    def to_device(self, experts):
        return Buffer.from_numpy(np.ascontiguousarray(experts, np.int32)).to(self.dev)

    def fetch(self, experts):
        return self.fetch_device(self.to_device(experts)).to(CPU()).to_numpy()

    def read_state(self): return self.state.to(CPU()).to_numpy()
    def read_pool(self): return self.pool.to(CPU()).to_numpy()


class Reference:
    """The same policy in plain Python, for one layer. Evicts the smallest (last use, slot)."""

    def __init__(self, slots):
        self.owner, self.stamp, self.clock, self.refused, self.miss = [None] * slots, [0] * slots, 0, 0, 0

    def fetch(self, experts):
        need = sorted({int(e) for e in experts.ravel()})
        if len(need) > len(self.owner):
            self.refused += 1
            return np.full(experts.shape, -1)
        self.clock += 1
        keep = {s for s, o in enumerate(self.owner) if o in need}
        free = sorted((s for s in range(len(self.owner)) if s not in keep), key=lambda s: (self.stamp[s], s))
        missing = [e for e in need if e not in self.owner]
        for e, s in zip(missing, free):
            self.owner[s] = e; keep.add(s)
        for s in keep: self.stamp[s] = self.clock
        self.miss += len(missing)
        at = {o: s for s, o in enumerate(self.owner)}
        return np.vectorize(lambda e: at[int(e)])(experts)
