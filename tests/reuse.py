"""Checks that reading only what is new in a conversation gives the same answers as reading all of it again, and shows the time saved.

Usage: MODELS=DIR ./run.sh tests/reuse.py /models/FILE.gguf data/gpt_oss/reference_long.json [slots]
"""

import json
import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np

from engine.engine import to_host
from engine.models import model_class
from support.checks import agreement, good_enough


def say(*a):
    print(*a, flush=True)


def likeliest(logits, n=20):
    """[(token, log-probability)...], the form `agreement` compares with."""
    p = logits.astype(np.float64)
    p -= p.max()
    p -= np.log(np.exp(p).sum())
    return [(i, p[i]) for i in np.argsort(-p)[:n]]


def follow(ids, answer, again):
    """The logits after the prompt and after every token of a given answer; tokens read; seconds to the first logits."""
    if again:
        e.held.clear()
    kept = e.in_memory(ids)
    t = time.perf_counter()
    out = [e.prefill(ids[kept:], kept)[1][-1]]
    seconds = time.perf_counter() - t
    for i, token in enumerate(answer):
        out.append(to_host(e.step([token], len(ids) + i)[0])[0].copy())
    return np.stack(out), len(ids) - kept, seconds


rows = {r["id"]: r for r in json.loads(Path(sys.argv[2]).read_text())}
slots = int(sys.argv[3]) if len(sys.argv) > 3 else None
e = model_class(sys.argv[1])(sys.argv[1], slots=slots, max_len=3400, log=say)
good = True


def check(name, first, ids, answer, read, exact=False):
    """`first` is what the engine has read before `ids`; `read` how many tokens of `ids` must then be left to read."""
    global good
    whole, _, slow = follow(ids, answer, again=True)
    follow(*first, again=True)
    ours, left, fast = follow(ids, answer, again=False)
    same, off, _ = zip(*(agreement(a, likeliest(b)) for a, b in zip(ours, whole)))
    ok = left == read and (np.array_equal(ours, whole) if exact else good_enough(same, off))
    good = good and ok
    equal = ", the same bit for bit" if np.array_equal(ours, whole) else ""
    say(
        f"{name}: {left} of {len(ids)} tokens read, {slow:.2f} s -> {fast:.2f} s; same top token {np.mean(same):.1%}, "
        f"log-probabilities off by {np.mean(off):.3f}{equal}  {'OK' if ok else 'FAIL'}"
    )


long, other = rows["ja_notes_3000"], rows["code_900"]
prompt, answer = long["prompt"], long["ids"]
follow(prompt[:600], [], again=True)  # a warm-up
check(
    "the same chunks", (prompt[: 2 * e.chunk], []), prompt, answer[:8], len(prompt) - 2 * e.chunk, exact=True
)
question = other["prompt"][300:400]
check("a new question", (prompt, answer), prompt + answer + question, answer[:48], len(question))
usual = e.chunk
whole, *_ = follow(prompt + answer + question, answer[:48], again=True)
e.chunk = 300
others, *_ = follow(prompt + answer + question, answer[:48], again=True)
e.chunk = usual
same, off, _ = zip(*(agreement(a, likeliest(b)) for a, b in zip(others, whole)))
say(
    f"  for comparison, all of it read again but 300 at once: same top token {np.mean(same):.1%}, "
    f"log-probabilities off by {np.mean(off):.3f}"
)
changed = prompt[:1500] + question + prompt[1600:]
check("changed in the middle", (prompt, answer), changed, answer[:32], len(prompt) - 1500)
begin = next(i for i, (a, b) in enumerate(zip(prompt, other["prompt"])) if a != b)  # the template's own words
check("another conversation", (other["prompt"], other["ids"]), prompt, answer[:32], len(prompt) - begin)
check("the same prompt again", (prompt, answer), prompt, answer[:32], 1)
say("OK" if good else "FAIL")
sys.exit(not good)
