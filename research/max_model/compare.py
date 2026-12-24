"""Compares the ways to build Gemma 4 in one process, so the 12 GB of experts are read from the disk only once.

Every variant answers the same prompts with llama.cpp's own tokens fed back, which gives the correctness and the speed in one pass.
They run in turn, forwards and then backwards.
Usage: MODELS=DIR ./run.sh research/max_model/compare.py /models/FILE.gguf [rounds] [variants, as ours,own32]
Give it MEM=20g and one variant at a time: with 17 GB, building a second one ran out of memory.
"""

import gc
import json
import mmap
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:1] = [str(ROOT), str(ROOT / "research/max_model")]
import numpy as np
from gemma4_max import Gemma4Max

from engine.engine import to_host
from engine.layers import BF, F32
from engine.models.gemma4 import Gemma4
from support.checks import agreement, good_enough
from support.llama_server import in_turn

SIZES = {"slots": 72, "max_len": 3200}
VARIANTS = {
    "ours": (Gemma4, {}),
    "own16": (Gemma4Max, {"own_attention": True, "between": BF}),
    "own32": (Gemma4Max, {"own_attention": True, "between": F32}),
    "max16": (Gemma4Max, {"own_attention": False, "between": BF}),
    "max32": (Gemma4Max, {"own_attention": False, "between": F32}),
}


class ReadOnce:
    """Lets go of the file's pages after each read: the experts are in pinned RAM by then, and the two together fill the container."""

    def read_experts(self, name):
        host = super().read_experts(name)
        self.file.data._mmap.madvise(mmap.MADV_DONTNEED)  # only pages that are not in use can be dropped
        fd = os.open(sys.argv[1], os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
        return host


def answer(e, r):
    """One prompt: (first choice the same, log-probabilities off by) for each step, the seconds to read it, and the milliseconds of each step."""
    n = len(r["prompt"])
    t = time.perf_counter()
    got, ms = [e.prefill(r["prompt"])[1][-1]], []
    read = time.perf_counter() - t
    for i, token in enumerate(r["ids"][:-1]):
        t = time.perf_counter()
        logits, best = e.step([token], n + i)
        to_host(best)
        ms.append((time.perf_counter() - t) * 1e3)
        got.append(to_host(logits)[0])
    return [agreement(g, top)[:2] for g, top in zip(got, r["top"])], read, ms


def report(name, kind, e, rows):
    before = e.counters()
    steps, reads, ms = zip(*(answer(e, r) for r in rows))
    after = e.counters()
    assert after.refused == 0, "calls refused"
    each = " ".join(f"{np.mean([off for _, off in s]):.3f}" for s in steps)
    same, off = zip(*sum(steps, []))
    ms, read = np.concatenate(ms), sum(reads) * 1e3 / sum(len(r["prompt"]) for r in rows)
    print(
        f"{name} {kind:5s}: same top token {np.mean(same):.2%}, off by {np.mean(off):.3f} ({each}) "
        f"{'OK  ' if good_enough(same, off) else 'FAIL'} | write {ms.mean():.2f} ms, median {np.median(ms):.2f}, "
        f"read {read:.2f} ms a token, hit rate {after.hit_rate(before):.1%}",
        flush=True,
    )


def main():
    files = {"short": "reference", "long": "reference_long"}
    texts = {k: json.loads((ROOT / f"data/gemma4/{f}.json").read_text()) for k, f in files.items()}
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    names = sys.argv[3].split(",") if len(sys.argv) > 3 else ["ours", "own32"]
    hosts = None
    for n, name in in_turn(names, rounds):
        kind, settings = VARIANTS[name]
        t = time.time()
        e = type(kind.__name__, (ReadOnce, kind), {})(
            sys.argv[1], **SIZES, **settings, hosts=hosts, log=lambda *a: None
        )
        hosts = [host for _, host in e.pools]  # the next one uses them too
        print(f"round {n + 1} {name}: built in {time.time() - t:.0f}s", flush=True)
        answer(e, texts["short"][0])  # fills the cache
        for kind, rows in texts.items():
            report(f"  {name:6s}", kind, e, rows)
        del e
        gc.collect()  # frees the VRAM for the next one


main()
