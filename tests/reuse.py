"""Checks that reading only what is new, in one conversation or in turns with another, gives the same answers as reading all of it again, and shows the time saved.

Usage: MODELS=DIR ./run.sh tests/reuse.py /models/FILE.gguf data/gpt_oss/reference_long.json [slots]
"""

import json
import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np

from engine.conversations import common
from engine.engine import to_host
from engine.models import model_class
from support.checks import agreement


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
        e.forget()
    kept = e.recall(ids)
    t = time.perf_counter()
    out = [e.prefill(ids[kept:], kept)[1][-1]]
    seconds = time.perf_counter() - t
    for i, token in enumerate(answer):
        out.append(to_host(e.step([token], len(ids) + i)[0])[0].copy())
    return np.stack(out), len(ids) - kept, seconds


rows = {r["id"]: r for r in json.loads(Path(sys.argv[2]).read_text())}
slots = int(sys.argv[3]) if len(sys.argv) > 3 else None
CHUNK = 512
e = model_class(sys.argv[1])(sys.argv[1], slots=slots, max_len=4800, log=say, chunk=CHUNK, keep=1 << 30)
good = True


def compare(ours, whole):
    same, off, _ = zip(*(agreement(a, likeliest(b)) for a, b in zip(ours, whole)))
    return np.mean(same), np.mean(off)


def check(name, first, ids, answer, read, exact=False):
    """`first`: the prompts and answers the engine has seen before `ids`; `read` how many tokens of `ids` must then be left to read."""
    global good
    whole, _, slow = follow(ids, answer, again=True)
    e.forget()
    for one in first:
        follow(*one, again=False)
    ours, left, fast = follow(ids, answer, again=False)
    same, off = compare(ours, whole)
    ok = left == read and (np.array_equal(ours, whole) if exact else same > 0.9 and off < max(0.1, 2 * usual))
    good = good and ok
    equal = ", the same bit for bit" if np.array_equal(ours, whole) else ""
    say(
        f"{name}: {left} of {len(ids)} tokens read, {slow:.2f} s -> {fast:.2f} s; same top token {same:.1%}, "
        f"log-probabilities off by {off:.3f}{equal}  {'OK' if ok else f'FAIL, {read} were to be read' + ', the same bit for bit' * exact}"
    )


long, other = rows["ja_notes_3000"], rows["code_900"]
prompt, answer = long["prompt"], long["ids"]
question = other["prompt"][300:400]
next_one = prompt + answer + question
follow(prompt[:600], [], again=True)  # a warm-up

# Rounding differs a little with how a text is cut into pieces. Going on from memory cannot be asked to do better than that.
whole, *_ = follow(next_one, answer[:48], again=True)
e.chunk = 300
others, *_ = follow(next_one, answer[:48], again=True)
e.chunk = CHUNK
same, usual = compare(others, whole)
say(
    f"to compare with, all read again but 300 at once: same top token {same:.1%}, log-probabilities off by {usual:.3f}"
)

talk, talk_2 = (prompt, answer), (other["prompt"], other["ids"])
# the end of a prompt may be read on its own (`tail`): with another end, both are cut at the same places
start = prompt[: 2 * CHUNK] + question[: e.past.tail]
check("the same chunks", [(start, [])], prompt, answer[:8], len(prompt) - 2 * CHUNK, exact=True)
check("a new question", [talk], next_one, answer[:48], len(question))
changed = prompt[:1500] + question + prompt[1600:]
points = (
    CHUNK * e.past.sparse if e.past.near else 1
)  # layers with a window can go on from a return point only
back = 1500 // points * points
check("changed in the middle", [talk], changed, answer[:32], len(prompt) - back)
begin = common(prompt, other["prompt"])  # the template's own words
if e.past.near and sum(map(len, talk_2)) > e.past.circle:
    begin = 0  # their windows are gone
check("another conversation", [talk_2], prompt, answer[:32], len(prompt) - begin)
check("the same prompt again", [talk], prompt, answer[:32], max(e.past.tail, 1))
check("back to the first of two", [talk, talk_2], next_one, answer[:48], len(question))
check(
    "back and forth",
    [talk, talk_2, (next_one, answer), (other["prompt"], [])],
    next_one + answer + question,
    answer[:8],
    len(question),
)
# what a model thinks before its answer is left out of its next question
thought = (answer * 8)[: 2 * CHUNK + e.c.window]
left = len(question) + e.past.tail
check("after a long thought", [(prompt, thought)], prompt + question, answer[:32], left)
check("that, in two conversations", [(prompt, thought), talk_2], prompt + question, answer[:32], left)
check(
    "its question ends differently",
    [(prompt, thought), talk_2],
    prompt[:-4] + question,
    answer[:32],
    len(question),
)
say(
    f"{sum(b.num_elements * 2 for k in e.past.kept for b in k.layers.values()) / 1e6:.0f} MB of layers that see everything in RAM"
)
say("OK" if good else "FAIL")
sys.exit(not good)
