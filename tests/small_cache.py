"""Checks that 8-bit experts give exactly the same answers through a small cache as with everything in VRAM.

Uses the first layers only, so it is quick. The prompt goes in pieces that need more experts at once than the small cache holds. Usage: small_cache.py MODEL REF [layers] [slots]
"""
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
from engine.engine import *

model, refs = map(Path, sys.argv[1:3]); layers, slots = [int(a) for a in sys.argv[3:5]] or (3, 20); out = []
ids = np.load(refs / "ids.npy")[:150]
for n in (64, slots):
    e = Engine(model, n, layers=layers, log=lambda *a: print(*a, flush=True)); e.chunk = 25    # more experts at once than fit
    rows = [e.prefill(ids[:60])[1]] + [e.step(ids[i:i + 1], i)[0].to(CPU()).to_numpy() for i in range(60, len(ids))]
    need, miss, refused = e.counters(); out.append(np.concatenate(rows)); print(f"{n} slots: {need} experts used, {miss} copied, {refused} refused", flush=True); assert not refused; del e
assert miss > 100, "too few copies to test anything"
same = np.array_equal(*out); print("same logits, bit for bit" if same else f"DIFFERENT: largest gap {np.abs(out[0] - out[1]).max()}"); sys.exit(not same)
