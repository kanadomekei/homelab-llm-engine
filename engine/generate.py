"""Generates text with the expert cache and shows where the time goes. Usage: generate.py MODEL BITS MESSAGE...

Several messages are one conversation: each is sent after the answer to the one before.

MODEL is OLMoE's folder with BITS 8 or 16, or the GGUF file of Gemma 4 or gpt-oss with BITS 4. Always takes the likeliest token.
"""

import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np

from engine.engine import to_host
from engine.models import open_model


def say(*a):
    print(*a, flush=True)


def all_hits(e):
    """Milliseconds a token when there is nothing to copy: the same token again and again."""
    ms = []
    for _ in range(150):
        t = time.perf_counter()
        to_host(e.step([100], 0)[1])
        ms.append((time.perf_counter() - t) * 1e3)
    return np.median(ms[50:])


def main(model, bits, texts):
    e, encode, decode, ends = open_model(model, bits, say)
    say(f"computing alone (all hits): {all_hits(e):.1f} ms per token")
    messages = []
    for text in texts:
        messages.append({"role": "user", "content": text})
        ids = encode(messages)
        if len(ids) >= e.max_len:
            raise SystemExit(f"the conversation has {len(ids)} tokens, and there is room for {e.max_len}")
        r = e.write(ids, 1000, ends)
        read = len(ids) - r.reused
        say(
            f"--- {len(ids)} prompt tokens, {r.reused} still in memory, the other {read} read in {r.read_ms * read / 1e3:.2f} s; "
            f"then {len(r.tokens)} tokens at {r.write_ms:.1f} ms ({1e3 / r.write_ms:.0f} per second), hit rate {r.hit_rate:.1%}"
        )
        answer = decode([t for t in r.tokens if t not in ends])
        say(answer or "(it was still thinking when the room for its answer ran out)")
        messages.append({"role": "assistant", "content": answer})


main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
