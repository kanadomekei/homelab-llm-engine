"""Checks the expert cache against a plain Python model, byte for byte. Usage: cache.py traces|edge|full"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(ROOT)
import numpy as np

from engine.cache import CLOCK, OVERFLOW, OWNER, STAMP, TOTAL_MISS
from support.plain_cache import ExpertCache, Reference

rng = np.random.default_rng(0)


def make(layers, slots, size, experts=64):
    """The cache, and a reference for each layer."""
    c = ExpertCache(layers, experts, slots, size)
    for l in range(layers):  # random bytes: every expert is different
        c.host_np[l] = rng.integers(0, 256, (experts, size), dtype=np.uint8)
    return c, [Reference(slots) for _ in range(layers)]


def check(c, refs, x, content=True):
    """Asks both for the experts x and compares slots, state and, with `content`, the bytes in VRAM."""
    got, state = c.fetch(x), c.read_state()
    pool = c.read_pool() if content else None
    for l, r in enumerate(refs):
        assert (got[:, l] == r.fetch(x[:, l])).all(), f"slots differ, layer {l}"
        slots, row = len(r.owner), state[l]
        owners = [0 if o is None else o + 1 for o in r.owner]
        assert (row[OWNER : OWNER + slots] == owners).all(), f"owners differ, layer {l}"
        assert (row[STAMP : STAMP + slots] == r.stamp).all()
        assert row[TOTAL_MISS] == r.miss and row[OVERFLOW] == r.refused
        for s, o in enumerate(r.owner if content else []):
            good = o is None or np.array_equal(pool[l, s], c.host_np[l, o])
            assert good, f"wrong bytes: layer {l} slot {s} expert {o}"


def recorded():
    """The experts [tokens, layers, k] of each recorded text, and how many of the tokens are its prompt."""
    for f in sorted((ROOT / "data/traces").glob("*.npz")):
        z = np.load(f)
        yield z["experts"].astype(np.int32), int(z["prompt_tokens"])


def traces():
    """Every recorded token, all 16 layers, small experts."""
    c, refs = make(16, 37, 1024)
    tokens = need = miss = 0
    for x, prompt in recorded():
        for t in range(len(x)):
            before = sum(r.miss for r in refs)
            check(c, refs, x[t : t + 1])
            tokens += 1
            if t >= prompt:
                need += x[t].size
                miss += sum(r.miss for r in refs) - before
    print(f"{tokens} tokens x 16 layers match; decode hit rate {1 - miss / need:.1%}")


def edge():
    """Random calls with 1-8 tokens at once, some needing more than the slots; then wrong numbers and a planted error."""
    for experts, slots in ((128, 76), (128, 128), (64, 8), (64, 37), (64, 64)):
        c, refs = make(2, slots, 4096, experts)
        for _ in range(400):
            n = int(rng.integers(1, 9))
            hot = int(rng.choice([8, 20, 40, 64] if experts == 64 else [8, 40, 90, 128]))
            pick = lambda: rng.choice(hot, 8, replace=False)
            check(c, refs, np.array([[pick() for _ in range(2)] for _ in range(n)]))
        refused, misses = [r.refused for r in refs], [r.miss for r in refs]
        print(f"{experts} experts, {slots} slots: 400 random calls match, refused {refused}, misses {misses}")
    wrong_numbers(c, refs)
    planted_error(c, refs)


def wrong_numbers(c, refs):
    pool, before = c.read_pool(), c.read_state()
    for bad in (-1, 64, 2**31 - 1):
        x = np.zeros((1, 2, 8), np.int32) + np.arange(8)
        x[0, :, 3] = bad
        assert (c.fetch(x) == -1).all()
    after = c.read_state()
    assert (after[:, :CLOCK] == before[:, :CLOCK]).all()
    assert (after[:, OVERFLOW] == before[:, OVERFLOW] + 3).all()
    assert np.array_equal(pool, c.read_pool())
    for r in refs:
        r.refused += 3
    print("invalid expert numbers refused, nothing changed")


def planted_error(c, refs):
    """The checker must notice one wrong bit."""
    x = np.zeros((1, 2, 8), np.int32) + np.arange(8)
    check(c, refs, x)
    c.host_np[1, refs[1].owner[5], 4095] ^= 1
    try:
        check(c, refs, x)
    except AssertionError as e:
        print("planted error found:", e)
    else:
        sys.exit("the checker missed a planted error")


def full():
    """The real expert size, first and last layer, 24 tokens of each text."""
    c, refs = make(2, 37, 3 * 2048 * 1024 * 2)
    tokens = 0
    for x, prompt in recorded():
        end = min(prompt + 24, len(x))
        for t in range(prompt, end):
            check(c, refs, x[t : t + 1][:, [0, 15]], content=t % 4 == 0)
            tokens += 1
        last = min(end, len(x) - 1)
        check(c, refs, x[last : last + 1][:, [0, 15]])
    size, misses = c.shape[3] / 1e6, [r.miss for r in refs]
    print(f"{tokens} tokens match at {size:.1f} MB per expert, misses {misses}")


mode, start = sys.argv[1], time.time()
{"traces": traces, "edge": edge, "full": full}[mode]()
print(f"{mode}: OK in {time.time() - start:.0f}s")
