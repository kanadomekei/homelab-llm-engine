"""Runs the whole model with the expert cache over the recorded texts and compares with the original model.

Prompts go in small chunks, the rest one token at a time, as in a chat. Usage: olmoe.py MODEL REF TRACES [bits] [slots]
bits: 8, 16, or 8/16 for 8-bit experts with everything else in 16 bits
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(ROOT)
import numpy as np

from engine.engine import to_host
from engine.models.olmoe import Olmoe
from support.checks import cache_contents, relative_error


def say(*a):
    print(*a, flush=True)


model, refs, traces = map(Path, sys.argv[1:4])
bits, _, rest = (sys.argv[4] if len(sys.argv) > 4 else "8").partition("/")
slots = int(sys.argv[5]) if len(sys.argv) > 5 else None
ref = lambda n: np.load(refs / f"{n}.npy", mmap_mode="r")
e = Olmoe(model, slots, log=say, bits=int(bits), rest=int(rest or bits))

names = [p["id"] for p in json.loads((ROOT / "tests/prompts.json").read_text())]
ids, at, rows, ms, need, miss = ref("ids"), 0, [], [], 0, 0
for name, n in zip(names, ref("lengths")):
    text, prompt = ids[at : at + n], int(np.load(traces / f"{name}.npz")["prompt_tokens"])
    at += n
    rows.append(e.prefill(text[:prompt])[1])
    before = e.counters()
    for i in range(prompt, n):
        t = time.perf_counter()
        logits, token = e.step(text[i : i + 1], i)
        to_host(token)
        ms.append((time.perf_counter() - t) * 1e3)
        rows.append(to_host(logits))
    after = e.counters()
    need += after.needed - before.needed
    miss += after.copied - before.copied
got = np.concatenate(rows)
assert e.counters().refused == 0, "a call overflowed the cache"

want, hf = ref("f32_logits"), ref("bf16_logits")
top = want.argmax(1)
same_top = lambda x: (x.argmax(1) == top).mean()
error, base = relative_error(got, want), relative_error(hf, want)
ok = error < 1.25 * base and same_top(got) > same_top(hf) - 0.01
say(f"transformers-bf16: error {base:.2%}, same top token {same_top(hf):.2%}")
say(f"MAX + cache:       error {error:.2%}, same top token {same_top(got):.2%}  {'OK' if ok else 'FAIL'}")

two = -np.partition(-want, 1, axis=1)[:, :2]
lead = two[:, 0] - two[:, 1]
for who, x in (
    ("transformers-bf16", hf),
    ("MAX + cache", got),
):  # is the order only swapped where it was close?
    other = x.argmax(1) != top
    say(
        f"{who}: {other.sum()} other top tokens; the original's lead there: median {np.median(lead[other]):.2f}, "
        f"largest {lead[other].max():.2f} (everywhere: median {np.median(lead):.2f})"
    )
say(f"typical error of one logit: {np.sqrt(np.mean((got - want) ** 2)):.2f}")
say(
    f"{len(ms)} single-token steps, {bits} bits, {e.slots} slots: hit rate {1 - miss / need:.1%}, "
    f"mean {np.mean(ms):.1f} ms, median {np.median(ms):.1f}, p95 {np.percentile(ms, 95):.1f}"
)
held, wrong = cache_contents(e.state, e.pools)
say(f"cache contents: {held} matrices checked, {wrong} differ from RAM")
sys.exit(not (ok and held and not wrong))
