"""Times one token's worth of expert arithmetic (16 layers, 8 experts each) with weights stored in 16, 8 and 4 bits, all in VRAM.

Usage: speed.py [rounds]
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[0] = str(ROOT)
import numpy as np
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, ops

NAMES = ["16 bits", "8 bits, scale per row", "8 bits, scale per 32", "4 bits, scale per 32"]
FORMS = [0, 1, 3]
POOL, LAYERS, USED = 16, 16, 8  # about 360 MB of VRAM
dev, g, cpu = Accelerator(), DeviceRef.GPU(), DeviceRef.CPU()
rng = np.random.default_rng(0)
t = time.time()


def pack(w, form):
    """Returns (bytes, scales, the values they stand for)."""
    one = np.zeros(32, np.float16)
    if form == 0:
        u = (w.view(np.uint32) >> 16).astype(np.uint16)
        return u.reshape(-1).view(np.uint8), one, (u.astype(np.uint32) << 16).view(np.float32)
    b = w if form == 1 else w.reshape(*w.shape[:-1], -1, 32)
    top = 7 if form == 3 else 127
    s = (np.abs(b).max(-1) / top).astype(np.float16)
    q = np.clip(np.rint(b / s[..., None].astype(np.float32)), -top - 1, top)
    back = (q * s[..., None]).astype(np.float32).reshape(w.shape)
    if form < 3:
        return q.astype(np.int8).reshape(-1).view(np.uint8), s.reshape(-1), back
    u = (q + 8).astype(np.uint8)
    return (u[..., :16] | u[..., 16:] << 4).reshape(-1), s.reshape(-1), back


shapes = [(2048, 2048), (2048, 1024)]  # gate and up; down
x = rng.standard_normal(2048).astype(np.float32)
xb = Buffer.from_numpy(x).to(dev)
y = Buffer(DType.float32, [USED * 2048], device=dev)
raw = [rng.standard_normal((POOL, n, k), np.float32) * 0.02 for n, k in shapes]
forms = []
for form in FORMS:
    packed = [pack(w, form) for w in raw]
    size = sum(p[0].nbytes + (p[1].nbytes if form else 0) for p in packed) / POOL
    bufs = [Buffer.from_numpy(np.ascontiguousarray(a)).to(dev) for p in packed for a in p[:2]]

    def build(which):
        B = BufferType
        with Graph(
            f"packed_{form}",
            custom_extensions=[ROOT / "research/fewer_bits/kernels"],
            input_types=[
                B(DType.float32, y.shape, g),
                B(DType.float32, [2048], g),
                *(B(b.dtype, b.shape, g) for b in bufs),
            ],
        ) as gr:
            y_, x_, *w = (v.buffer for v in gr.inputs)
            u = lambda v: ops.constant(v, DType.uint32, device=cpu)
            for call, (m, first) in enumerate(which):
                ops.inplace_custom(
                    "packed.gemv",
                    device=g,
                    values=[
                        y_,
                        x_,
                        w[2 * m],
                        w[2 * m + 1],
                        u(shapes[m][0]),
                        u(shapes[m][1]),
                        u(POOL),
                        u(first),
                    ],
                    parameters={"FORMAT": form},
                )
            gr.output()
        return gr

    session = InferenceSession(devices=[dev])
    load = lambda which: session.init(session.compile(build(which)))
    for m, (n, k) in enumerate(shapes):  # right answers first
        load([(m, 13)]).execute(y, xb, *bufs)
        got = y.to(CPU()).to_numpy().reshape(USED, n)
        want = np.stack([packed[m][2][(13 + e) % POOL] @ x[:k] for e in range(USED)])
        err = np.abs(got - want).max() / np.abs(want).max()
        assert err < 1e-4, (NAMES[form], m, err)
    forms.append((load([(m, l * USED % POOL) for l in range(LAYERS) for m in (0, 1)]), bufs, size))
    print(f"{NAMES[form]:22s} right, {size / 1e6:5.2f} MB an expert   {time.time() - t:.0f}s", flush=True)
times = [[] for _ in forms]
for r in range(int(sys.argv[1]) if len(sys.argv) > 1 else 60):
    for i in rng.permutation(len(FORMS)):
        model, bufs, _ = forms[i]
        model.execute(y, xb, *bufs)
        dev.synchronize()
        a = time.perf_counter()
        for _ in range(4):
            model.execute(y, xb, *bufs)
        dev.synchronize()
        times[i].append((time.perf_counter() - a) * 1e3 / 4)
base = np.array(times[0])
for i, a in enumerate(times):
    print(
        f"{NAMES[FORMS[i]]:22s} {np.median(a):5.2f} ms a token (95%: {np.percentile(a, 95):.2f})  x{np.median(np.array(a) / base):.2f} of 16 bits, reads {forms[i][2] * USED * LAYERS / np.median(a) / 1e6:.0f} GB/s"
    )
