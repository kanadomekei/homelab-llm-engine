"""Times recorded and replayed steps against ordinary ones with a model's real weights, and checks that the answers are the same.

Both write the same text (llama.cpp's answers) and take turns every 8 tokens; a second pass swaps the turns.
Usage: MODELS=DIR ./run.sh benchmarks/replay.py /models/FILE.gguf data/gemma4/reference.json [prompts]
"""

import json
import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np

from engine.engine import to_host
from engine.models import model_class

TURN = 8


def say(*a):
    print(*a, flush=True)


rows = json.loads(Path(sys.argv[2]).read_text())[: int(sys.argv[3]) if len(sys.argv) > 3 else None]
e = model_class(sys.argv[1])(sys.argv[1], log=say)
before = e.counters()
e.step([100], 0)
once = e.c.layers * e.c.k
say(
    f"experts counted by the first replayed step: {e.counters().needed - before.needed} ({once} if it ran once)"
)

ms, sent = {True: {}, False: {}}, {True: [], False: []}  # keyed by whether the step was replayed
for r in rows:
    n, passes = len(r["prompt"]), []
    for swap in (False, True):
        e.prefill(r["prompt"])
        got = []
        for i, token in enumerate(r["ids"][:-1]):
            e.replays = (i // TURN % 2 == 0) != swap
            start = time.perf_counter()
            logits, best = e.step([token], n + i)
            handed_over = time.perf_counter()
            to_host(best)
            done = time.perf_counter()
            if i % TURN:  # the first of each turn may pay for the switch
                ms[e.replays][r["id"], i] = (done - start) * 1e3
                sent[e.replays].append((handed_over - start) * 1e3)
            got.append(to_host(logits)[0].copy())
        passes.append(np.stack(got))
    gap = np.abs(passes[0] - passes[1])
    same = np.array_equal(*passes)
    verdict = (
        "same logits, bit for bit"
        if same
        else f"{(gap > 0).any(1).sum()} steps differ, by at most {gap.max():.3f}"
    )
    say(f"{r['id']:12s} {len(got)} steps in both ways: {verdict}")

both = sorted(ms[True].keys() & ms[False].keys())
ordinary, replayed = (np.array([ms[k][j] for j in both]) for k in (False, True))
for name, v, k in (("ordinary", ordinary, False), ("replayed", replayed, True)):
    say(
        f"{name}: median {np.median(v):.2f} ms, mean {v.mean():.2f}, p95 {np.percentile(v, 95):.2f}; "
        f"handed over in {np.median(sent[k]):.2f} ms"
    )
saved = np.median(ordinary - replayed)
say(f"the same token in both ways ({len(both)} pairs): replay saves {saved:.2f} ms (median)")
