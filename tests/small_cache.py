"""Checks that 8-bit experts give exactly the same answers through a small cache as with everything in VRAM.

Uses the first layers only, so it is quick. The prompt goes in pieces that need more experts at once than the small cache holds. Usage: small_cache.py MODEL REF [layers] [slots]
"""

import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np

from engine.engine import to_host
from engine.models.olmoe import Olmoe

PROMPT = 60


def answers(slots):
    """The logits for the whole text, and the cache's counters."""
    e = Olmoe(model, slots, layers=layers, log=lambda *a: print(*a, flush=True))
    e.chunk = 25  # more experts at once than fit
    rows = [e.prefill(ids[:PROMPT])[1]]
    rows += [to_host(e.step(ids[i : i + 1], i)[0]) for i in range(PROMPT, len(ids))]
    done = e.counters()
    print(
        f"{slots} slots: {done.needed} experts used, {done.copied} copied, {done.refused} refused", flush=True
    )
    assert not done.refused
    return np.concatenate(rows), done


model, refs = map(Path, sys.argv[1:3])
layers, small = [int(a) for a in sys.argv[3:5]] or (3, 20)
ids = np.load(refs / "ids.npy")[:150]
want, _ = answers(64)
got, done = answers(small)
assert done.copied > 100, "too few copies to test anything"
same = np.array_equal(got, want)
print("same logits, bit for bit" if same else f"DIFFERENT: largest gap {np.abs(got - want).max()}")
sys.exit(not same)
