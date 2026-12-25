"""Checks that tokens are picked as often as they should be, and quickly. Needs no GPU. Usage: uvx --with numpy python tests/sampling.py"""

import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np

from engine.sampling import USUAL, sampler

TIMES = 6000
rng = np.random.default_rng(0)
logits = rng.normal(0, 2, 200_000).astype(np.float32)
first = rng.choice(len(logits), 8, replace=False)
logits[first] = 14, 13.5, 13, 12, 11, 9, 8.9, 8.8
failed = False


def right(temperature, top_k=0, top_p=1.0, min_p=0.0):
    """The shares, straight from the definition."""
    p = np.exp(logits.astype(np.float64) / temperature - logits.max() / temperature)
    order = np.argsort(-p)
    keep = np.ones(len(p), bool)
    keep[top_k or len(p) :] = False
    keep &= p[order] >= min_p
    share = np.where(keep, p[order], 0)
    share /= share.sum()
    share[np.cumsum(share) - share >= top_p] = 0
    out = np.zeros(len(p))
    out[order] = share / share.sum()
    return out


for how in (
    {"temperature": 1.0},
    {"temperature": 0.5},
    {"temperature": 2.0, "top_p": 0.5},
    {"temperature": 1.0, "top_k": 64, "top_p": 0.95},
    {"temperature": 1.0, "top_k": 3},
    USUAL,
):
    choose, start = sampler(**how, seed=1), time.perf_counter()
    got = np.bincount([choose(logits) for _ in range(TIMES)], minlength=len(logits)) / TIMES
    ms = (time.perf_counter() - start) * 1e3 / TIMES
    want = right(**how)
    off = np.abs(got[first] - want[first]).max()
    outside = got[want == 0].sum()
    ok = off < 0.025 and outside < 0.001
    failed |= not ok
    print(
        "OK  " if ok else "FAIL",
        how,
        f"off by {off:.3f}, {outside:.4f} not allowed, {ms:.2f} ms a token",
        flush=True,
    )
same = [[f(logits) for _ in range(20)] for f in (sampler(1.0, seed=5), sampler(1.0, seed=5))]
failed |= same[0] != same[1] or sampler(0) is not None
print("FAIL" if failed else "OK")
sys.exit(failed)
