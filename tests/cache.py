"""Checks the expert cache against a plain Python model, byte for byte. Usage: cache.py traces|edge|full"""
import sys, time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np
from engine.cache import *

rng = np.random.default_rng(0)
TRACES = Path(__file__).resolve().parents[1] / "data/traces"

def make(layers, slots, size, experts=64):
    c = ExpertCache(layers, experts, slots, size)
    for l in range(layers):                                   # random bytes: every expert is different
        c.host_np[l] = rng.integers(0, 256, (experts, size), dtype=np.uint8)
    return c, [Reference(slots) for _ in range(layers)]

def check(c, refs, x, content=True):
    got, st = c.fetch(x), c.read_state()
    pool = c.read_pool() if content else None
    for l, r in enumerate(refs):
        assert (got[:, l] == r.fetch(x[:, l])).all(), f"slots differ, layer {l}"
        S = len(r.owner)
        assert [o or 0 for o in st[l, OWNER:OWNER + S]] == [0 if o is None else o + 1 for o in r.owner], f"owners differ, layer {l}"
        assert (st[l, STAMP:STAMP + S] == r.stamp).all() and st[l, TOTAL_MISS] == r.miss and st[l, OVERFLOW] == r.refused
        if content:
            for s, o in enumerate(r.owner):
                assert o is None or np.array_equal(pool[l, s], c.host_np[l, o]), f"wrong bytes: layer {l} slot {s} expert {o}"

def traces():
    for f in sorted(TRACES.glob("*.npz")):
        z = np.load(f); yield f.stem, z["experts"].astype(np.int32), int(z["prompt_tokens"])

mode, t0 = sys.argv[1], time.time()
if mode == "traces":                                          # every recorded token, all 16 layers, small experts
    c, refs = make(16, 37, 1024); n = need = miss = 0
    for name, x, p in traces():
        for t in range(len(x)):
            before = sum(r.miss for r in refs)
            check(c, refs, x[t:t + 1]); n += 1
            if t >= p: need += 128; miss += sum(r.miss for r in refs) - before
    print(f"{n} tokens x 16 layers match; decode hit rate {1 - miss / need:.1%}")
elif mode == "edge":
    for experts, slots in ((128, 76), (128, 128), (64, 8), (64, 37), (64, 64)):
        c, refs = make(2, slots, 4096, experts)
        for i in range(400):                                  # 1-8 tokens at once, some need more than the slots
            n = int(rng.integers(1, 9)); hot = int(rng.choice([8, 20, 40, 64] if experts == 64 else [8, 40, 90, 128]))
            check(c, refs, np.array([[rng.choice(hot, 8, replace=False) for _ in range(2)] for _ in range(n)]))
        print(f"{experts} experts, {slots} slots: 400 random calls match, refused {[r.refused for r in refs]}, misses {[r.miss for r in refs]}")
    pool, st = c.read_pool(), c.read_state()
    for bad in (-1, 64, 2**31 - 1):
        x = np.zeros((1, 2, 8), np.int32) + np.arange(8); x[0, :, 3] = bad
        assert (c.fetch(x) == -1).all()
    s2 = c.read_state(); assert (s2[:, :OVERFLOW][:, :CLOCK] == st[:, :CLOCK]).all() and (s2[:, OVERFLOW] == st[:, OVERFLOW] + 3).all()
    assert np.array_equal(pool, c.read_pool()); print("invalid expert numbers refused, nothing changed")
    for r in refs: r.refused += 3
    x = np.zeros((1, 2, 8), np.int32) + np.arange(8); check(c, refs, x)
    c.host_np[1, refs[1].owner[5], 4095] ^= 1                 # the checker must notice one wrong bit
    try: check(c, refs, x)
    except AssertionError as e: print("planted error found:", e)
    else: sys.exit("the checker missed a planted error")
elif mode == "full":                                          # real expert size, first and last layer
    c, refs = make(2, 37, 3 * 2048 * 1024 * 2); n = 0
    for name, x, p in traces():
        for t in range(p, len(x), 1):
            if t - p >= 24: break
            check(c, refs, x[t:t + 1][:, [0, 15]], content=t % 4 == 0); n += 1
        check(c, refs, x[t:t + 1][:, [0, 15]])
    print(f"{n} tokens match at {c.shape[3] / 1e6:.1f} MB per expert, misses {[r.miss for r in refs]}")
print(f"{mode}: OK in {time.time() - t0:.0f}s")
