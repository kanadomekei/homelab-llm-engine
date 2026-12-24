"""Times the GPU reading experts from pinned RAM with different numbers of blocks, next to MAX's plain copy. Usage: transfer.py [rounds]"""

import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[2])
import numpy as np
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

from engine.cache import CLOCK, MAX_EXPERTS, MISSES, WIDTH, pinned

HOST, SLOTS, SIZE, CALLS = 256, 37, 2048 * 1024 * 6, 64  # 256 experts = 3.2 GB of host memory
SLOT, EXPERT = CLOCK + 8, CLOCK + 8 + MAX_EXPERTS  # as in kernels/copy_bench.mojo
dev, g, cpu = Accelerator(), DeviceRef.GPU(), DeviceRef.CPU()
host = pinned(dev, DType.uint8, [HOST, SIZE])
view = host.to_numpy()
rng = np.random.default_rng(0)
for e in range(HOST):
    view[e] = (e * 7 + 1) % 251
pool = Buffer(DType.uint8, [SLOTS, SIZE], device=dev)
u32 = lambda x: Buffer.from_numpy(np.array(x, np.uint32))
with Graph(
    "copy_bench",
    custom_extensions=[Path(__file__).parent / "kernels"],
    input_types=[
        BufferType(DType.int32, [CALLS, WIDTH], g),
        BufferType(DType.uint8, [SLOTS, SIZE], g),
        TensorType(DType.uint8, [HOST, SIZE], cpu),
        TensorType(DType.uint32, [], cpu),
    ],
) as graph:
    s, p, h, grid = graph.inputs
    for i in range(CALLS):
        ops.inplace_custom(
            "copy_bench.copy",
            device=g,
            values=[s.buffer, p.buffer, h.tensor, ops.constant(i, DType.uint32, device=cpu), grid.tensor],
        )
    graph.output()
session = InferenceSession(devices=[dev])
model = session.init(session.compile(graph))


def queue(misses, distinct):  # `distinct` experts in all, spread over the calls
    some = rng.permutation(HOST)[:distinct]
    s = np.zeros((CALLS, WIDTH), np.int32)
    s[:, MISSES] = misses
    for i, r in enumerate(s):
        r[SLOT : SLOT + misses], r[EXPERT : EXPERT + misses] = (
            rng.permutation(SLOTS)[:misses],
            some[(i * misses + np.arange(misses)) % distinct],
        )
    return s


cases = [256, 4, 8, 12, 16, 24, 32, 64]  # blocks of 256 threads
work, rates = [(1, 256), (2, 256), (8, 256)], {}
for n in range(int(sys.argv[1]) if len(sys.argv) > 1 else 8):
    for w in work:
        misses, distinct = w
        q = queue(misses, distinct)
        state = Buffer.from_numpy(q).to(dev)
        for case in [(["plain"] + cases)[i] for i in rng.permutation(len(cases) + 1)]:

            def run(rows=CALLS):
                if case != "plain":
                    return model.execute(state, pool, host, u32(case))
                for r in q[:rows]:
                    for j in range(misses):
                        pool[int(r[SLOT + j]), :].inplace_copy_from(host[int(r[EXPERT + j]), :])

            if misses == 1:
                run()  # a sleeping GPU is slow; the 6.4 GB calls do not need this
            dev.synchronize()
            t = time.perf_counter()
            run()
            dev.synchronize()
            rates.setdefault((case, w), []).append(CALLS * misses * SIZE / (time.perf_counter() - t) / 1e9)
            if n == 0:  # the last call's slots must hold the right experts
                got = pool.to(CPU()).to_numpy()
                for j in range(misses):
                    assert (got[q[-1][SLOT + j]] == view[q[-1][EXPERT + j], 0]).all(), (case, w)
print(
    "median GB/s, and the median ratio to 256 blocks in the same round\n"
    + " " * 30
    + "".join(f"{f'{m} per call of {d}':>18s}" for m, d in work)
)
for case in ["plain"] + cases:
    name = "plain copy" if case == "plain" else f"{case} blocks"
    print(
        f"{name:30s}"
        + "".join(
            f"{np.median(rates[case, w]):10.1f}  x{np.median(np.divide(rates[case, w], rates[cases[0], w])):4.2f} "
            for w in work
        )
    )
