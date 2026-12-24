"""Can a CPU thread and the GPU share one step of a MAX graph without the CPU stalling the GPU queue?

Each of 16 layers: the GPU writes a request to pinned RAM, a C thread answers, the GPU adds the answer. All of it is queued up front.
  max   MAX's own launch_host_func and wait_host_value
  poll  the GPU writes a mark, the CPU watches it; then a small kernel watches for the CPU's mark
  none  the same copies without the CPU
Usage: round_trip.py [threads] [quick]
"""

import ctypes
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[0] = str(ROOT)
import numpy as np
from max.driver import CPU, Accelerator, Buffer, CompletionFlag
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, ops
from max.nn._graph_ops import launch_host_func, wait_host_value

from engine.cache import pinned

T = int(sys.argv[1]) if len(sys.argv) > 1 else 6
quick = "quick" in sys.argv
L, W, POOL = 16, 2048, 8 if quick else 48  # layers, values per request, different experts in RAM
subprocess.run(
    [
        "gcc",
        "-O3",
        "-march=x86-64-v3",
        "-ffast-math",
        "-shared",
        "-fPIC",
        "-pthread",
        ROOT / "research/cpu_and_gpu/worker.c",
        "-o",
        "/tmp/worker.so",
        "-lm",
    ],
    check=True,
)
lib = ctypes.CDLL("/tmp/worker.so")
at = lambda a: ctypes.c_void_p(a.ctypes.data)
dev, g, cpu = Accelerator(), DeviceRef.GPU(), DeviceRef.CPU()
req, resp = (pinned(dev, DType.float32, [L, W]) for _ in range(2))
bell = pinned(dev, DType.int32, [48])
step = pinned(dev, DType.int32, [1])
burn = pinned(dev, DType.int32, [1])
calls, waits = pinned(dev, DType.int64, [L, 2]), pinned(dev, DType.int64, [L, 2])
x, junk = Buffer.from_numpy(np.zeros((1, W), np.float32)).to(dev), Buffer(DType.float32, [256], device=dev)

flag = CompletionFlag(dev)
flag.signal(0x5AFEF1A9)
memory = open("/proc/self/mem", "rb", buffering=0)


def peek(a, n):
    try:
        memory.seek(a)
        return memory.read(n)
    except (OSError, ValueError, OverflowError):
        return b""


words = np.frombuffer(peek(flag._unsafe_ptr, 128), np.uint64)
homes = [int(p) for p in words if p > 4096 and peek(int(p), 8) == (0x5AFEF1A9).to_bytes(8, "little")]
assert homes, "the flag's memory was not found"
flag.reset()  # the C thread must write the value itself; there is no public address


def graph(kind):
    B = BufferType
    with Graph(
        f"round_trip_{kind}",
        custom_extensions=[ROOT / "research/cpu_and_gpu/kernels"],
        input_types=[
            B(DType.float32, [1, W], g),
            B(DType.float32, [L, W], cpu),
            B(DType.float32, [L, W], cpu),
            B(DType.int32, [48], cpu),
            B(DType.int32, [1], cpu),
            B(DType.int32, [1], cpu),
            B(DType.float32, [256], g),
            *[B(DType.int64, [2], cpu)] * (2 * L),
        ],
    ) as gr:
        x, req, resp, bell, step, burn, junk, *pay = (v.buffer for v in gr.inputs)
        u = lambda v: ops.constant(v, DType.uint32, device=cpu)
        op = lambda name, *v: ops.inplace_custom("host_bench." + name, device=g, values=list(v))
        for l in range(L):
            op("copy", req, x, u(l), u(0), u(0))
            if kind == "max":
                launch_host_func(pay[l], g)
            if kind == "poll":
                op("ring", bell, step, u(l + 1))
            op("burn", junk, burn)
            if kind == "max":
                wait_host_value(pay[L + l], g)
            if kind == "poll":
                op("wait", bell, step, u(l + 1))
            op("copy", x, resp, u(0), u(l), u(1))
        gr.output()
    return gr


session = InferenceSession(devices=[dev])
t = time.time()
models = {k: session.init(session.compile(graph(k))) for k in ("none", "max", "poll")}
print(f"compiled in {time.time() - t:.0f}s", flush=True)
rng = np.random.default_rng(0)
W3 = 3 * 2048 * 1024
weights = (rng.standard_normal((POOL, W3), np.float32) * 0.02).view(np.uint32) >> 16
weights = weights.astype(np.uint16)
f32 = lambda a: (a.astype(np.uint32) << 16).view(np.float32)
count = 0


def run(kind, n, gpu=0, us=0, experts=0):
    """Milliseconds per step for n steps."""
    global count
    lib.work(us, experts)
    burn.to_numpy()[0] = gpu
    ms = []
    if kind == "none":
        resp.to_numpy()[:] = 1
    inputs = [
        x,
        req,
        resp,
        bell,
        step,
        burn,
        junk,
        *[calls[l, :] for l in range(L)],
        *[waits[l, :] for l in range(L)],
    ]
    for _ in range(n):
        dev.synchronize()
        step.to_numpy()[0] = count
        w = waits.to_numpy()
        for l in range(L):
            w[l] = flag._unsafe_ptr, count + l + 1
        t = time.perf_counter()
        models[kind].execute(*inputs)
        q = time.perf_counter()
        dev.synchronize()
        ms.append(((time.perf_counter() - t) * 1e3, (q - t) * 1e3))
        if kind != "none":
            count += L
            assert flag.load() == count, (flag.load(), count)
    assert bell.to_numpy()[32] == 0, "the GPU gave up waiting"
    return np.array(ms)


calls.to_numpy()[:] = (
    ctypes.cast(lib.on_queue, ctypes.c_void_p).value,
    1,
)  # the second value is not used, but may not be 0


def fresh():
    lib.start(
        at(req.to_numpy()),
        at(resp.to_numpy()),
        at(bell.to_numpy()),
        ctypes.c_void_p(homes[0]),
        L,
        W,
        T,
        at(weights),
        POOL,
    )


def restart():  # each way counts from zero
    global count
    lib.finish()
    dev.synchronize()
    flag.reset()
    count = 0
    fresh()


fresh()
mid = lambda a: (
    f"{np.median(a[:, 0]):6.2f} ms (95%: {np.percentile(a[:, 0], 95):5.2f}, queued in {np.median(a[:, 1]):.2f})"
)
n = 20 if quick else 300


def sum_now():
    return x.to(CPU()).to_numpy()


for k in ("none", "max", "poll"):  # 1. an instant answer: what does asking cost?
    restart()
    run(k, 10)
    before = sum_now()[0, 0]
    r = run(k, n)
    after = sum_now()
    assert (after == before + n * L).all(), "wrong sums"
    print(f"{k:5s} instant answers      {mid(r)}  sums right", flush=True)
steps = 2000
a = None
for _ in range(6):
    a = run("none", 20, steps)
    steps = max(100, int(steps * 8 / max(np.median(a[:, 0]) - 0.3, 0.05)))  # about 0.5 ms of GPU work a layer
g_ms = np.median(run("none", 40, steps)[:, 0])
print(f"GPU work alone               {g_ms:6.2f} ms", flush=True)
for k in ("max", "poll"):
    restart()
    run(k, 10)
    c = run(k, n // 3, 0, 500)
    b = run(k, n // 3, steps, 500)  # 2. do both sides run at the same time?
    print(
        f"{k:5s} CPU work alone         {mid(c)}\n{k:5s} both at once           {mid(b)}   one after the other would be {g_ms + np.median(c[:, 0]):.1f}",
        flush=True,
    )
v = rng.standard_normal(2048, np.float32) * 0.1
y = np.zeros(2048, np.float32)
lib.single(at(v), at(y), 3)
gu, down = (
    f32(weights[3][: 2048 * 2048]).reshape(2048, 2048),
    f32(weights[3][2048 * 2048 :]).reshape(2048, 1024),
)
h = gu @ v
want = down @ (h[:1024] / (1 + np.exp(-h[:1024])) * h[1024:])
print(f"CPU expert against NumPy: error {np.linalg.norm(y - want) / np.linalg.norm(want):.1e}")
ts = []
for i in range(30 if quick else 400):
    t = time.perf_counter()
    lib.single(at(v), at(y), i % POOL)
    ts.append((time.perf_counter() - t) * 1e3)
print(
    f"one expert on {T} CPU threads  {np.median(ts):6.3f} ms (95%: {np.percentile(ts, 95):.3f}) = {W3 * 2 / np.median(ts) / 1e6:.0f} GB/s",
    flush=True,
)
for k in ("max", "poll"):
    restart()
    run(k, 5, 0, 0, 1)
    print(f"{k:5s} 1 expert a layer       {mid(run(k, n // 3, 0, 0, 1))}", flush=True)  # 3. the real thing
lib.finish()
