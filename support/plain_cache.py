"""The expert cache on its own, without a model, and the same policy in plain Python to compare it with."""

import numpy as np
from max.driver import Buffer
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

from engine.cache import WIDTH, new_state, pinned
from engine.engine import Runtime, to_host
from engine.layers import GPU, KERNELS, number


class ExpertCache(Runtime):
    """`fetch(experts[tokens, layers, k])` returns the slots, after filling the pool."""

    def __init__(self, layers, experts, slots, size, k=8):
        super().__init__()
        self.shape = layers, experts, slots, size
        self.host = pinned(self.dev, DType.uint8, [layers, experts, size])
        self.host_np = self.host.to_numpy()  # a view: writes land in pinned memory
        self.pool = Buffer(DType.uint8, [layers, slots, size], device=self.dev)
        self.state = self.put(new_state(layers))
        self.model = self.load(self.graph(k))

    def graph(self, k):
        layers, experts, slots, size = self.shape
        types = [
            TensorType(DType.int32, ["tokens", layers, k], GPU),
            BufferType(DType.int32, [layers, WIDTH], GPU),
            BufferType(DType.uint8, [layers, slots, size], GPU),
            TensorType(
                DType.uint8, [layers, experts, size], DeviceRef.CPU()
            ),  # MAX takes pinned memory only as a CPU input
        ]
        with Graph("expert_cache", custom_extensions=KERNELS, input_types=types) as g:
            x, state, pool, host = g.inputs
            out = []
            for l in range(layers):
                e = x.tensor[:, l, :]
                values = [e, state.buffer, pool.buffer, host.tensor, number(l)]
                found = ops.inplace_custom(
                    "expert_cache.fetch",
                    device=GPU,
                    values=values,
                    out_types=[TensorType(DType.int32, e.shape, GPU)],
                )
                out.append(found[0].tensor)
            g.output(ops.stack(out, axis=1))
        return g

    def fetch_device(self, x):
        return self.model.execute(x, self.state, self.pool, self.host)[0]

    def to_device(self, experts):
        return self.put(np.asarray(experts, np.int32))

    def fetch(self, experts):
        return to_host(self.fetch_device(self.to_device(experts)))

    def read_state(self):
        return to_host(self.state)

    def read_pool(self):
        return to_host(self.pool)


class Reference:
    """The same policy in plain Python, for one layer. Evicts the smallest (last use, slot)."""

    def __init__(self, slots):
        self.owner, self.stamp = [None] * slots, [0] * slots
        self.clock = self.refused = self.miss = 0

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
            self.owner[s] = e
            keep.add(s)
        for s in keep:
            self.stamp[s] = self.clock
        self.miss += len(missing)
        at = {o: s for s, o in enumerate(self.owner)}
        return np.vectorize(lambda e: at[int(e)])(experts)
