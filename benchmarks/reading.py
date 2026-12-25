"""Splits the time gpt-oss needs to read a long prompt: copying experts against computing, and the computing into parts.

Real weights and a real prompt. With only the first layers, all their experts fit in VRAM, so the same text can be read with copies and without.
The parts come from models with parts taken out; the text passes through them wrongly, but the work of what is left stays the same.
Usage: MODELS=DIR ./run.sh benchmarks/reading.py /models/FILE.gguf data/gpt_oss/reference_long.json whole|copies|parts [layers] [tokens at once]
"""

import gc
import json
import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np

from engine.engine import to_host
from engine.models import gpt_oss
from engine.models.gpt_oss import GptOss
from engine.modules import CachedExperts

TIMES = 5
prompts = sorted((r["prompt"] for r in json.loads(Path(sys.argv[2]).read_text())), key=len)
layers = int(sys.argv[4]) if len(sys.argv) > 4 else 12
at_once = int(sys.argv[5]) if len(sys.argv) > 5 else 2048


def say(*a):
    print(*a, flush=True)


def read(e, ids):
    """Reads a prompt several times. Returns the median milliseconds a token, and the experts asked for and copied each time."""
    ms = []
    for k in range(TIMES + 1):  # the first is a warm-up
        if k == 1:
            before = e.counters()
        t = time.perf_counter()
        for a in range(0, len(ids), e.chunk):
            token = e.step(ids[a : a + e.chunk], a)[1]
        to_host(token)
        ms.append((time.perf_counter() - t) * 1e3 / len(ids))
    after = e.counters()
    return np.median(ms[1:]), (after.needed - before.needed) / TIMES, (after.copied - before.copied) / TIMES


def show(name, e, ids):
    ms, needed, copied = read(e, ids)
    size = sum(int(np.prod(h.shape[1:])) for h in e.pools[0][1])
    say(
        f"{name:34s} {len(ids)} tokens, {e.chunk} at once: {ms:.3f} ms a token, {ms * len(ids):6.0f} ms in all; "
        f"{copied:.0f} of {needed:.0f} experts copied, {copied * size / 1e9:.1f} GB"
    )
    return ms


def whole():
    """The engine as it is used, with several amounts of tokens at once."""
    e = GptOss(sys.argv[1], slots=23, max_len=3200, log=say)
    for chunk in (512, 1024, 2048):
        e.chunk = chunk
        for ids in (prompts[0], prompts[-1]):
            show("all layers, 23 slots", e, ids)


def copies():
    hosts = None
    for slots in (32, 23):
        e = GptOss(sys.argv[1], slots=slots, max_len=3200, log=say, layers=layers, hosts=hosts)
        hosts = [host for _, host in e.pools]
        for chunk in (512, 1024, 2048):
            e.chunk = chunk
            show(f"{layers} layers, {slots} slots", e, prompts[-1])
        del e
        gc.collect()


def parts():
    def only_choose(self, x):
        index, weight = self.gate(x)
        return x * weight.sum(axis=-1) + index.sum(axis=-1).cast(x.dtype)

    def only_products(self, x, conversation, **_):
        return self.o_proj(self.qkv(x)[:, : self.q_weight_dim])

    experts, attention = CachedExperts.forward, gpt_oss.OwnAttention.forward
    nothing = lambda self, x, *_, **__: x
    variants = {
        "everything": (experts, attention),
        "without the experts": (only_choose, attention),
        "attention: only its two products": (nothing, only_products),
        "also without the products": (nothing, nothing),
    }
    hosts, last = None, None
    for name, (CachedExperts.forward, gpt_oss.OwnAttention.forward) in variants.items():
        e = GptOss(sys.argv[1], slots=32, max_len=3200, log=lambda *_: None, layers=layers, hosts=hosts)
        e.chunk = at_once
        hosts = [host for _, host in e.pools]
        ms = show(name, e, prompts[-1])
        if last:
            say(f"    so the part taken out took {last - ms:.3f} ms a token")
        last = ms
        if name == [*variants][-1]:
            t = time.perf_counter()
            for a in range(0, len(prompts[-1]), e.chunk):
                e.new_inputs(prompts[-1][a : a + e.chunk], a)
            say(
                f"    of the rest, looking the words up on the CPU: {(time.perf_counter() - t) * 1e3 / len(prompts[-1]):.3f} ms"
            )
        del e
        gc.collect()


{"whole": whole, "copies": copies, "parts": parts}[sys.argv[3]]()
