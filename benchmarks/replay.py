"""Times recorded and replayed steps against ordinary ones with Gemma 4's real weights, and checks that the answers are the same.

Both write the same text (llama.cpp's answers) and take turns every 8 tokens; a second pass swaps the turns.
Usage: MODELS=DIR ./run.sh benchmarks/replay.py /models/FILE.gguf data/gemma4/reference.json [prompts]
"""
import json
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
from engine.engine import *
from engine.models.gemma4 import Gemma4

say = lambda *a: print(*a, flush=True); rows = json.loads(Path(sys.argv[2]).read_text())[:int(sys.argv[3]) if len(sys.argv) > 3 else None]
e = Gemma4(sys.argv[1], log=say); host = lambda b: b.to(CPU()).to_numpy().copy(); ms, sent = {True: [], False: []}, {True: [], False: []}
c0 = e.counters(); e.step([100], 0); say(f"experts counted by the first replayed step: {e.counters()[0] - c0[0]} ({e.c.layers * e.c.k} if it ran once)")
for r in rows:
    n = len(r["prompt"]); seen = []
    for swap in (False, True):
        e.prefill(r["prompt"]); got = []
        for i, t in enumerate(r["ids"][:-1]):
            e.replays = (i // 8 % 2 == 0) != swap; t0 = time.perf_counter(); out = e.step([t], n + i); t1 = time.perf_counter(); host(out[1]); t2 = time.perf_counter()
            if i % 8: ms[e.replays].append((swap, r["id"], i, (t2 - t0) * 1e3)); sent[e.replays].append((t1 - t0) * 1e3)      # the first of each turn may pay for the switch
            got.append(host(out[0])[0])
        seen.append(np.stack(got))
    d = np.abs(seen[0] - seen[1]); say(f"{r['id']:12s} {len(got)} steps in both ways: " + ("same logits, bit for bit" if np.array_equal(*seen) else f"{(d > 0).any(1).sum()} steps differ, by at most {d.max():.3f}"))
a = {k: {(name, i): t for _, name, i, t in v} for k, v in ms.items()}; both = sorted(a[True].keys() & a[False].keys()); x, y = (np.array([a[k][j] for j in both]) for k in (False, True))
for name, v, k in (("ordinary", x, False), ("replayed", y, True)): say(f"{name}: median {np.median(v):.2f} ms, mean {v.mean():.2f}, p95 {np.percentile(v, 95):.2f}; handed over in {np.median(sent[k]):.2f} ms")
say(f"the same token in both ways ({len(both)} pairs): replay saves {np.median(x - y):.2f} ms (median)")
