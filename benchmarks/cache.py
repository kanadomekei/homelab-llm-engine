"""Times the expert cache at the real expert size, on forced misses and on the recorded traces."""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(ROOT)
import numpy as np
from max.driver import Buffer
from max.dtype import DType

from engine.cache import MISSES, TOTAL_MISS, TOTAL_NEED, new_state, pinned
from support.plain_cache import ExpertCache

SIZE, SLOTS = 3 * 2048 * 1024 * 2, 37


def timed(c, experts):
    x = c.to_device(experts)
    t = time.perf_counter()
    c.fetch_device(x)
    c.dev.synchronize()
    return (time.perf_counter() - t) * 1e3


def reset(c):
    c.state.inplace_copy_from(Buffer.from_numpy(new_state(2)))


def plain_copy(c):
    """MAX's own copy from pinned RAM, in GB/s: the most the cache could reach."""
    src = pinned(c.dev, DType.uint8, [SIZE])
    dst = Buffer(DType.uint8, [SIZE], device=c.dev)
    rates = []
    for _ in range(7):
        t = time.perf_counter()
        for _ in range(40):
            dst.inplace_copy_from(src)
        c.dev.synchronize()
        rates.append(40 * SIZE / (time.perf_counter() - t) / 1e9)
    print(f"plain copy: {np.median(rates):.1f} GB/s ({min(rates):.1f}-{max(rates):.1f})")
    return np.median(rates)


def forced_misses(c):
    print("misses per layer | ms per call (2 layers) median, p95 | GB/s")
    for m in (0, 1, 2, 4, 8):
        reset(c)
        ms = []
        # Walk m new experts per call through 56 experts; the 37 slots have always forgotten them. 8 - m stay fixed.
        for i in range(120):
            new = [(i * m + j) % 56 for j in range(m)]
            ms.append(timed(c, np.tile(new + list(range(56, 64 - m)), (1, 2, 1))))
        misses = c.read_state()[:, MISSES]
        assert (misses == m).all(), misses
        median, p95 = np.percentile(ms[20:], (50, 95))
        rate = f"{2 * m * SIZE / median / 1e6:.1f}" if m else "-"
        print(f"{m:16d} | {median:6.2f} {p95:6.2f} | {rate}")


def recorded_traces(c, copy_rate):
    """The 16 layers replayed as 8 pairs; the times are added up."""
    texts = [np.load(f) for f in sorted((ROOT / "data/traces").glob("*.npz"))]
    texts = [(z["experts"].astype(np.int32), int(z["prompt_tokens"])) for z in texts]
    pairs, miss, need = [], 0, 0
    for pair in range(8):
        reset(c)
        ms = []
        for x, prompt in texts:
            for t in range(len(x)):
                if t == prompt:
                    before = c.read_state()
                took = timed(c, x[t : t + 1, 2 * pair : 2 * pair + 2])
                if t >= prompt:
                    ms.append(took)
            done = c.read_state() - before
            miss += done[:, TOTAL_MISS].sum()
            need += done[:, TOTAL_NEED].sum()
        pairs.append(ms)
    ms = np.sum(pairs, 0)
    print(
        f"traces: {len(ms)} tokens, hit rate {1 - miss / need:.1%}, fetch time per token mean {ms.mean():.1f} ms, "
        f"median {np.median(ms):.1f}, p95 {np.percentile(ms, 95):.1f}"
    )
    print(f"copy only at the plain copy speed would be {miss * SIZE / len(ms) / copy_rate / 1e6:.1f} ms")


cache = ExpertCache(2, 64, SLOTS, SIZE)
cache.host_np[:] = 1
rate = plain_copy(cache)
forced_misses(cache)
recorded_traces(cache, rate)
