"""Expert-cache hit rate for decode tokens. Usage: simulate.py TRACES_DIR"""

import sys
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

GBPS, EXPERT = 16.7e9, 3 * 2048 * 1024 * 2  # measured copy speed; bf16 expert bytes
T = {f.stem: np.load(f) for f in sorted(Path(sys.argv[1]).glob("*.npz"))}
T = {k: (v["experts"], int(v["prompt_tokens"])) for k, v in T.items()}
names = list(T)
L, K = T[names[0]][0].shape[1:]
E = 64
SLOTS = [8, 12, 16, 24, 32, 37, 40, 48, 56, 64]


def seq(order):
    """(experts, counted?) per token; prompt tokens warm the cache but are not counted."""
    return [(row, i >= T[n][1]) for n in order for i, row in enumerate(T[n][0])]


def lru(tokens, slots, layer):
    c, hit, tot = OrderedDict(), 0, 0
    for row, count in tokens:
        for e in row[layer]:
            e = int(e)
            h = e in c
            if h:
                c.move_to_end(e)
            hit += h and count
            tot += count
        for e in row[layer]:  # insert after lookup: one token needs all K at once
            e = int(e)
            c[e] = 1
            c.move_to_end(e)
        while len(c) > slots:
            c.popitem(last=False)
    return hit, tot


def lfu(tokens, slots, layer, decay=0.98):
    c, f, hit, tot = set(), np.zeros(E), 0, 0
    for row, count in tokens:
        need = {int(e) for e in row[layer]}
        hit += len(need & c) * count
        tot += K * count
        f *= decay
        for e in need:
            f[e] += 1
        c |= need
        while len(c) > slots:
            c.remove(min(c - need, key=lambda e: f[e]))
    return hit, tot


def belady(tokens, slots, layer):
    """Upper bound: evicts the expert whose next use is furthest away."""
    n = len(tokens)
    nxt = np.full((n, E), n)
    last = np.full(E, n)
    for t in range(n - 1, -1, -1):
        nxt[t] = last
        last[tokens[t][0][layer]] = t
    c, hit, tot = set(), 0, 0
    for t, (row, count) in enumerate(tokens):
        need = {int(e) for e in row[layer]}
        hit += len(need & c) * count
        tot += K * count
        c |= need
        while len(c) > slots:
            c.remove(max(c - need, key=lambda e: nxt[t][e]))
    return hit, tot


def static(train, tokens, slots, layer):
    cnt = Counter(int(e) for row, _ in train for e in row[layer])
    keep = {e for e, _ in cnt.most_common(slots)}
    h = [int(e) in keep for row, count in tokens if count for e in row[layer]]
    return sum(h), len(h)


def rate(fn):
    r = [fn(l) for l in range(L)]
    return sum(a for a, _ in r) / sum(b for _, b in r), [a / b for a, b in r]


dec = sum(v[0].shape[0] - v[1] for v in T.values())
print(f"{len(T)} prompts, {dec} decode tokens, {L} layers, {K} of {E} experts")
allseq = seq(names)
print("\nslots/layer  VRAM GB | chance  static  LRU    LFU    best   | LRU miss ms/token")
for s in SLOTS:
    st = [static(seq([m for m in names if m != n]), seq([n]), s, l) for n in names for l in range(L)]
    st = sum(a for a, _ in st) / sum(b for _, b in st)
    r, per = rate(lambda l: lru(allseq, s, l))
    f, _ = rate(lambda l: lfu(allseq, s, l))
    b, _ = rate(lambda l: belady(allseq, s, l))
    print(
        f"{s:6d}      {s * L * EXPERT / 1e9:6.1f}  | {s / E:5.1%}  {st:5.1%}  {r:5.1%}  {f:5.1%}  {b:5.1%}  | "
        f"{(1 - r) * L * K * EXPERT / GBPS * 1e3:5.1f}   layers {min(per):.0%}-{max(per):.0%}"
    )
print("\nper prompt at 37 slots (LRU, cold start then its own prompt):")
for n in names:
    x, p = T[n]
    r, _ = rate(lambda l: lru(seq([n]), 37, l))
    u = np.mean([len(np.unique(x[:p, l])) for l in range(L)])
    print(f"  {n:11s} hit {r:5.1%} | prompt {p:4d} tokens touch {u:4.1f} of {E} experts per layer")
same = np.mean(
    [
        [len(set(x[t, l]) & set(x[t - 1, l])) / K for l in range(L)]
        for x, p in T.values()
        for t in range(p + 1, len(x))
    ]
)
print(f"\nexperts reused from the previous token: {same:.1%} (chance {K / E:.1%})")
