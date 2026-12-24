"""Feeds llama.cpp's own answers to our Gemma 4 and compares the likeliest next tokens at every step, then shows the speed.

The prompt goes in chunks, the answer one token at a time, as in a chat. Usage: MODELS=DIR ./run.sh tests/gemma4.py /models/FILE.gguf data/gemma4/reference.json [slots] [prompts]
"""
import json
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
from engine.engine import *
from engine.models.gemma4 import Gemma4

say = lambda *a: print(*a, flush=True); rows = json.loads(Path(sys.argv[2]).read_text())[:int(sys.argv[4]) if len(sys.argv) > 4 else None]
e = Gemma4(sys.argv[1], max_len=max(2048, max(len(r["prompt"]) + len(r["ids"]) for r in rows)), slots=int(sys.argv[3]) if len(sys.argv) > 3 else 76, log=say); host = lambda b: b.to(CPU()).to_numpy()
same, off, lead, ms = [], [], [], []
for r in rows:
    got = [e.prefill(r["prompt"])[1][-1]]; a = e.counters()
    for i, t in enumerate(r["ids"][:-1]):
        s = time.perf_counter(); logits, token = e.step([t], len(r["prompt"]) + i); host(token); ms.append((time.perf_counter() - s) * 1e3); got.append(host(logits)[0])
    b = e.counters(); mine, gap = [], []
    for g, top in zip(got, r["top"]):
        g = g.astype(np.float64); p = g - g.max(); p -= np.log(np.exp(p).sum()); ids, want = np.array([t[0] for t in top]), np.array([t[1] for t in top])
        likely = want > -7; gap.append(np.abs(p[ids] - want)[likely].mean()); mine.append(p.argmax() == ids[0])
        if not mine[-1]: lead.append(want[0] - want[1])
    same += mine; off += gap; say(f"{r['id']:12s} {len(r['prompt']):4d} + {len(got)} tokens: same top token {np.mean(mine):6.1%}, log-probabilities off by {np.mean(gap):.3f}, hit rate {1 - (b[1] - a[1]) / (b[0] - a[0]):.1%}")
good = np.mean(same) > 0.95 and np.mean(off) < 0.1; say(f"all: same top token {np.mean(same):.2%}, log-probabilities off by {np.mean(off):.3f} on average (tokens above 0.1%)  {'OK' if good else 'FAIL'}")
if lead: say(f"where the top token differs, llama.cpp's first choice leads by {np.median(lead):.2f} (median), {max(lead):.2f} (largest)")
say(f"{len(ms)} single-token steps, {e.slots} slots: mean {np.mean(ms):.1f} ms, median {np.median(ms):.1f}, p95 {np.percentile(ms, 95):.1f}"); assert e.counters()[2] == 0, "calls refused"
wrong = sum(not np.array_equal(host(p)[s], h.to_numpy()[o - 1]) for l, (pool, hosts) in enumerate(e.pools) for p, h in zip(pool, hosts) for s, o in enumerate(host(e.state)[l, OWNER:OWNER + e.slots]) if o) if len(rows) < 3 else None
if wrong is not None: say(f"matrices in VRAM that differ from RAM: {wrong}")
sys.exit(not good or bool(wrong))
