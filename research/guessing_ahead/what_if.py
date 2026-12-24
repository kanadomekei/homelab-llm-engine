"""Would guessing ahead pay off? Computed from recorded data only; no GPU. Usage: what_if.py MODEL REF TRACES [ANSWERS.jsonl...]

1. Prompt lookup: guess the next tokens from an earlier copy of the last few, and check several tokens in one step.
2. The same steps through the expert cache: how many experts must be copied per token?
3. Look-ahead: guess a layer's experts from an earlier layer's output, and copy them early.
"""

import json
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

model, refs, traces = map(Path, sys.argv[1:4])
ROOT = Path(__file__).resolve().parents[2]
SLOTS, COPY, L, K = 37, 0.54, 16, 8  # slots per layer; ms to copy one expert (research/transfer)
OTHER, EXPERTS, COMPUTE = 3.4, 4.1, 7.5  # ms per one-token step with every expert in VRAM (research/compute)
ids, lengths, picks = (np.load(refs / f"{n}.npy") for n in ("ids", "lengths", "f32_experts"))
ends = np.cumsum(lengths)
names = [p["id"] for p in json.loads((ROOT / "tests/prompts.json").read_text())]
texts = [
    (n, a, b, a + int(np.load(traces / f"{n}.npz")["prompt_tokens"]))
    for n, a, b in zip(names, ends - lengths, ends)
]
tok = Tokenizer.from_file(str(model / "tokenizer.json"))
enc = lambda s: tok.encode(s, add_special_tokens=False).ids


def guess(s, t, most, shortest):
    """Tokens that followed the latest earlier copy of the last 4, 3, ... tokens of s[:t]."""
    for n in range(4, shortest - 1, -1):
        if t < n + 1:
            continue
        tail = s[t - n : t]
        for i in range(t - n - 1, -1, -1):
            if s[i : i + n] == tail:
                return s[i + n : min(i + n + most, t)]
    return []


def steps(s, start, most, shortest):
    """Yields (position, guesses, how many were right) for each step of writing s[start:]."""
    t = start
    while t < len(s):
        g = guess(s, t, most, shortest) if most else []
        g = g[: len(s) - t - 1]
        right = 0
        while right < len(g) and s[t + right] == g[right]:
            right += 1
        yield t, g, right
        t += right + 1


print("1. Tokens written per step (1.00 = no guessing). Guesses from an earlier copy of at least N tokens")


def per_step(s, start, most, shortest):
    r = list(steps(s, start, most, shortest))
    return (len(s) - start) / len(r), sum(x[2] for x in r) / max(1, sum(len(x[1]) for x in r))


sets = [("OLMoE " + n, [(ids[a:b].tolist(), p - a)]) for n, a, b, p in texts]
git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout
edits = []
for f in (
    "stage3/engine.py",
    "stage2/olmoe.py",
    "stage1/kernels/expert_cache.mojo",
    "stage3/verify.py",
):  # older versions, under the names they had then
    v = [git("show", f"{c}:{f}") for c in git("log", "--format=%h", "--", f).split()]
    edits += [
        (enc(old) + enc(new), len(enc(old)))
        for new, old in zip(v, v[1:])
        if new and new != old and len(new) < 16000
    ]
sets.append((f"rewriting a file with changes ({len(edits)} edits)", edits))
qs = {}
for path in sys.argv[4:]:
    q = Path(path).parent / "questions.json"
    qs = qs or {(x["set"], x["id"]): x["prompt"] for x in json.loads(q.read_text())}
    for r in map(json.loads, open(path)):
        p = enc(qs[r["set"], r["id"]])
        s = (p + enc(r["thinking"] + r["answer"]))[:4000]
        sets.append((f"chat model: {r['set']}", [(s, len(p))]))
merged = OrderedDict()
for name, xs in sets:
    merged.setdefault(name, []).extend(xs)
for name, xs in merged.items():
    row = []
    for most, shortest in ((3, 2), (3, 3), (7, 3)):
        n = sum(len(s) - p for s, p in xs)
        r = [list(steps(s, p, most, shortest)) for s, p in xs]
        row.append(
            (
                n / sum(map(len, r)),
                sum(x[2] for y in r for x in y) / max(1, sum(len(x[1]) for y in r for x in y)),
            )
        )
    print(f"  {name[:48]:48s} {n:6d} tokens | " + " | ".join(f"{a:4.2f}, {b:4.0%} right" for a, b in row))
print("  columns: up to 3 guesses, N = 2 | up to 3, N = 3 | up to 7, N = 3\n")

print("2. Experts copied per written token (OLMoE's own texts, 37 slots, LRU)")


class LRU:
    def __init__(self):
        self.c = [OrderedDict() for _ in range(L)]

    def use(self, l, need):
        c = self.c[l]
        miss = [e for e in need if e not in c]
        for e in need:
            c[e] = 1
            c.move_to_end(e)
        while len(c) > SLOTS:
            c.popitem(last=False)
        return miss


where = {}
for i, t in enumerate(ids):
    where.setdefault(int(t), []).append(i)
rng = np.random.default_rng(0)


def like(t, near):  # a wrong guess was never run: use the same token elsewhere, or a random place
    w = where.get(int(t))
    return picks[w[np.argmin(np.abs(np.array(w) - near))]] if w else picks[rng.integers(len(picks))]


def cost(k, misses):
    return OTHER + max(EXPERTS * k**0.5, 0) + np.maximum(misses * COPY - EXPERTS / L, 0).sum()


table = {}
for most, shortest in ((0, 2), (3, 2), (3, 3)):
    cache = LRU()
    for name, a, b, p in texts:
        s = ids[a:b].tolist()
        copies, written, n, ms = 0, 0, 0, 0.0
        for t in range(a, p - 1, 4):
            for l in range(L):
                cache.use(l, set(picks[t : min(t + 4, p - 1), l].ravel().tolist()))
        for t, g, right in steps(s, p - a, most, shortest):
            rows = [picks[a + t - 1]] + [
                picks[a + t + i] if i < right else like(x, a + t) for i, x in enumerate(g)
            ]
            m = np.array(
                [len(cache.use(l, set(np.concatenate([r[l] for r in rows]).tolist()))) for l in range(L)]
            )
            copies += m.sum()
            written += right + 1
            n += 1
            ms += cost(len(rows), m)
        table.setdefault(name, []).append((written, n, copies, ms))
table["all"] = [tuple(map(sum, zip(*(table[n][i] for n in names)))) for i in range(3)]
for name, r in table.items():
    print(
        f"  {name:11s}"
        + " | ".join(
            f"{w / n:4.2f} tokens a step, {c / w:4.1f} copies and {ms / w:4.1f} ms a token"
            for w, n, c, ms in r
        )
    )
print("  columns: no guessing | up to 3 guesses, N = 2 | up to 3, N = 3")

print("\n3. Guessing layer l's experts early (tokens written by the model)")
head = {}
for f in sorted(model.glob("*.safetensors")):
    with open(f, "rb") as h:
        n = int.from_bytes(h.read(8), "little")
        meta = json.loads(h.read(n))
    for k, t in meta.items():
        if k.endswith(("mlp.gate.weight", "post_attention_layernorm.weight")):
            raw = np.fromfile(
                f,
                np.uint16,
                (t["data_offsets"][1] - t["data_offsets"][0]) // 2,
                offset=8 + n + t["data_offsets"][0],
            )
            head[k] = (raw.astype(np.uint32) << 16).view(np.float32).reshape(t["shape"])
rows = np.concatenate([np.arange(p, b) for _, _, b, p in texts])
group = np.concatenate([np.full(b - p, i) for i, (_, _, b, p) in enumerate(texts)])
true = np.zeros((L, len(rows), 64), bool)
for l in range(L):
    np.put_along_axis(true[l], picks[rows, l], True, 1)


def router(l, h):
    x = (
        h
        / np.sqrt((h * h).mean(1, keepdims=True) + 1e-5)
        * head[f"model.layers.{l}.post_attention_layernorm.weight"]
    )
    return x @ head[f"model.layers.{l}.mlp.gate.weight"].T


H = {i: np.load(refs / f"f32_h{i}.npy", mmap_mode="r")[rows] for i in range(L)}


def scores(ahead):
    """Layer l's router on the output of layer l - ahead, plus a constant learned from the other texts."""
    out = np.full((L, len(rows), 64), -np.inf, np.float32)
    for l in range(ahead - 1, L):
        raw = router(l, H[l - ahead + 1])
        for i in range(len(texts)):
            o, m = group != i, group == i
            rate = true[l][o].mean(0) + 1e-3
            seen = np.zeros_like(raw[o], bool)
            np.put_along_axis(seen, np.argpartition(-raw[o], 8, 1)[:, :8], True, 1)
            out[l][m] = raw[m] + 0.5 * raw[o].std() * np.log(rate / (seen.mean(0) + 1e-3))
    return out


def play(score, extra, ahead, margin=-np.inf):
    """Runs the cache with two clocks: one for computing, one for copying. Up to `extra` guessed experts a layer are queued for
    copying when layer l - ahead is done; the missing ones when the layer has chosen. A layer ends when its own experts are there."""
    cache, late, early, wasted, now, link = LRU(), 0, 0, 0, 0.0, 0.0
    for t in range(len(rows)):
        done = [now] * (ahead + 1)  # when the last layers ended
        for l in range(L):
            c = cache.c[l]
            need = picks[rows[t], l].tolist()
            got, ready = [], now
            if extra and np.isfinite(score[l, t, 0]):
                order = np.argsort(-score[l, t])
                limit = score[l, t, order[8]] + margin
                got = [int(e) for e in order[:8] if int(e) not in c and score[l, t, e] >= limit][:extra]
                for e in got:
                    c[e] = 1
                    c.move_to_end(e)
                    link = max(link, done[-ahead]) + COPY
                    if e in need:
                        ready = link
                while len(c) > SLOTS:
                    c.popitem(last=False)
            m = cache.use(l, need)
            chosen = done[-1] + OTHER / L
            for _ in m:
                link = max(link, chosen) + COPY
                ready = link
            now = max(chosen + EXPERTS / L, ready + EXPERTS / L / 2)  # the last arrival still has to be used
            done.append(now)
            late += len(m)
            early += len(got)
            wasted += len(set(got) - set(need))
    n = len(rows)
    return late / n, early / n, wasted / n, now / n


base = play(None, 0, 1)
print(f"  no guessing: {base[0]:5.1f} copies a token, about {base[3]:.1f} ms (measured: 17.9)")
for ahead, what in ((1, "when the previous layer is done"), (2, "one layer earlier")):
    s = scores(ahead)
    ok = np.isfinite(s[:, 0, 0])
    top = np.zeros_like(true)
    np.put_along_axis(top, np.argpartition(-s, 8, 2)[:, :, :8], True, 2)
    print(f"  {what}: {(top & true)[ok].sum() / true[ok].sum():.0%} of the 8 guessed right (chance 12%)")
    sd = s[ok].std()
    perfect = np.where(true, 1.0, 0.0)
    perfect[~ok] = -np.inf
    for label, sc, extra, margin in (
        ("up to 1", s, 1, 0),
        ("up to 2", s, 2, 0),
        ("up to 8", s, 8, 0),
        ("up to 8, only the clearer ones", s, 8, 0.25 * sd),
        ("up to 8, only the clearest", s, 8, 0.5 * sd),
        ("perfect guesses", perfect, 8, 0.5),
    ):
        r = play(sc, extra, ahead, margin)
        print(
            f"    {label:31s} {r[0]:5.1f} late, {r[1]:5.1f} early of which {r[2]:4.1f} not needed, about {r[3]:4.1f} ms ({r[3] / base[3] - 1:+.0%})"
        )
