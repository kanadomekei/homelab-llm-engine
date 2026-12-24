"""Feeds llama.cpp's own answers to our engine and compares the likeliest next tokens at every step, then shows the speed.

The prompt goes in chunks, the answer one token at a time, as in a chat. Usage: MODELS=DIR ./run.sh tests/gguf_model.py /models/FILE.gguf data/gemma4/reference.json [slots] [prompts]
"""

import json
import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np

from engine.engine import to_host
from engine.models import model_class
from support.checks import agreement, cache_contents, good_enough


def say(*a):
    print(*a, flush=True)


rows = json.loads(Path(sys.argv[2]).read_text())[: int(sys.argv[4]) if len(sys.argv) > 4 else None]
longest = max(len(r["prompt"]) + len(r["ids"]) for r in rows)
slots = int(sys.argv[3]) if len(sys.argv) > 3 else None
Engine = model_class(sys.argv[1])
Engine.Config.like_llama_cpp = True  # where it differs from the original model on purpose
e = Engine(sys.argv[1], slots=slots, max_len=max(2048, longest), log=say)
same, off, leads, ms = [], [], [], []
for r in rows:
    n = len(r["prompt"])
    got = [e.prefill(r["prompt"])[1][-1]]
    before = e.counters()
    for i, token in enumerate(r["ids"][:-1]):
        t = time.perf_counter()
        logits, best = e.step([token], n + i)
        to_host(best)
        ms.append((time.perf_counter() - t) * 1e3)
        got.append(to_host(logits)[0])
    hit = e.counters().hit_rate(before)
    agree, gap, lead = zip(*(agreement(g, top) for g, top in zip(got, r["top"])))
    same += agree
    off += gap
    leads += [x for x, ok in zip(lead, agree) if not ok]
    say(
        f"{r['id']:12s} {n:4d} + {len(got)} tokens: same top token {np.mean(agree):6.1%}, "
        f"log-probabilities off by {np.mean(gap):.3f}, hit rate {hit:.1%}"
    )
good = good_enough(same, off)
say(
    f"all: same top token {np.mean(same):.2%}, log-probabilities off by {np.mean(off):.3f} on average "
    f"(tokens above 0.1%)  {'OK' if good else 'FAIL'}"
)
if leads:
    say(
        f"where the top token differs, llama.cpp's first choice leads by {np.median(leads):.2f} (median), "
        f"{max(leads):.2f} (largest)"
    )
say(
    f"{len(ms)} single-token steps, {e.slots} slots: mean {np.mean(ms):.1f} ms, median {np.median(ms):.1f}, "
    f"p95 {np.percentile(ms, 95):.1f}"
)
assert e.counters().refused == 0, "calls refused"
if len(rows) < 3:  # slow, so only in short runs
    held, wrong = cache_contents(e.state, e.pools)
    say(f"cache contents: {held} matrices checked, {wrong} differ from RAM")
    good = good and not wrong
sys.exit(not good)
