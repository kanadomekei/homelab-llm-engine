"""Times the expert cache at the real expert size, on forced misses and on the recorded traces."""
import sys, time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np
from engine.cache import *

SIZE, SLOTS = 3 * 2048 * 1024 * 2, 37
c = ExpertCache(2, 64, SLOTS, SIZE); c.host_np[:] = 1
def timed(x):
    t = time.perf_counter(); c.fetch_device(x); c.dev.synchronize(); return (time.perf_counter() - t) * 1e3
def reset(): c.state.inplace_copy_from(Buffer.from_numpy(np.zeros((2, WIDTH), np.int32)))

src = pinned(c.dev, DType.uint8, [SIZE]); dst = Buffer(DType.uint8, [SIZE], device=c.dev)
r = []
for _ in range(7):
    t = time.perf_counter()
    for _ in range(40): dst.inplace_copy_from(src)
    c.dev.synchronize(); r.append(40 * SIZE / (time.perf_counter() - t) / 1e9)
print(f"plain copy: {np.median(r):.1f} GB/s ({min(r):.1f}-{max(r):.1f})")

print("misses per layer | ms per call (2 layers) median, p95 | GB/s")
for m in (0, 1, 2, 4, 8):
    reset(); ts = []
    # walk m new experts per call through 56 experts; the 37 slots have always forgotten them. 8-m stay fixed.
    for i in range(120):
        new = [(i * m + j) % 56 for j in range(m)]
        x = c.to_device(np.tile(new + list(range(56, 64 - m)), (1, 2, 1))); ts.append(timed(x))
    st = c.read_state(); ts = ts[20:]; med = np.median(ts)
    assert (st[:, MISSES] == m).all(), st[:, MISSES]
    print(f"{m:16d} | {med:6.2f} {np.percentile(ts, 95):6.2f} | " + (f"{2 * m * SIZE / med / 1e6:.1f}" if m else "-"))

runs, miss, need = [], 0, 0                                   # 16 layers replayed as 8 pairs; times are added up
data = [(z["experts"].astype(np.int32), int(z["prompt_tokens"])) for z in map(np.load, sorted((Path(__file__).resolve().parents[1] / "data/traces").glob("*.npz")))]
for pair in range(8):
    reset(); ts = []
    for x, p in data:
        for t in range(len(x)):
            if t == p: s0 = c.read_state()
            ms = timed(c.to_device(x[t:t + 1, 2 * pair:2 * pair + 2]))
            if t >= p: ts.append(ms)
        s1 = c.read_state(); miss += (s1 - s0)[:, TOTAL_MISS].sum(); need += (s1 - s0)[:, TOTAL_NEED].sum()
    runs.append(ts)
tok = np.sum(runs, 0)
print(f"traces: {len(tok)} tokens, hit rate {1 - miss / need:.1%}, fetch time per token mean {tok.mean():.1f} ms, median {np.median(tok):.1f}, p95 {np.percentile(tok, 95):.1f}")
print(f"copy only at the plain copy speed would be {miss * SIZE / len(tok) / np.median(r) / 1e6:.1f} ms")
