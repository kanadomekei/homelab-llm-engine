"""Compares this project's OLMoE with llama.cpp on the same prompts, one after the other, several rounds.

Usage: llama_cpp.py GGUF... [--rounds N] [--only NAME,...] [--tokens N]    (uses the llama.cpp in the llama-swap image)
With several files, NAME@1 means the second one. For 8 bits: llama_cpp.py Q8.gguf EXPERTS-ONLY-Q8.gguf --only ours-8,llama-gpu,ours-8e,llama-gpu@1
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(ROOT)
from support.llama_server import LlamaServer, cache_report, in_turn, limits, result_of, vram_used

OURS = {"ours": "16", "ours-8": "8", "ours-8e": "8/16"}  # 8e: only the experts in 8 bits
BASE = "-c 512 -np 1 -b 512 -t 8 -fit off --no-webui -lv 4"
CONFIGS = {  # 7103 MiB = 37 slots x 16 layers x 12.6 MB, as in our pool
    "llama-cache": "-ngl all -cmoe --moe-cache-mib 7103 -lm none",
    "llama-static": "-ngl all -ncmoe 7 -lm none",  # 9 whole layers of experts in VRAM: 7.2 GB
    "llama-cmoe": "-ngl all -cmoe -lm none",  # every expert on the CPU
    "llama-gpu": "-ngl all -lm none",  # everything in VRAM: only fits in 8 bits
    "llama-cpu": "-ngl 0 -lm none --device none",
}


def recorded_prompts():
    """The prompts of the recorded texts as tokens, by name."""
    ref = lambda n: np.load(ROOT / f"data/reference/{n}.npy")
    ids, lengths, prompts, at = ref("ids"), ref("lengths"), {}, 0
    for q, n in zip(json.loads((ROOT / "tests/prompts.json").read_text()), lengths):
        k = int(np.load(ROOT / f"data/traces/{q['id']}.npz")["prompt_tokens"])
        prompts[q["id"]] = ids[at : at + k].tolist()
        at += n
    return prompts


def ours(bits):
    script = [ROOT / "run.sh", "benchmarks/ours.py", "data/models/olmoe", "/cache/prompts.json", bits]
    return result_of(script, timeout=900)


def llama(name, files, prompts, new):
    """Returns the results, the VRAM it took, and the server's log."""
    name, _, which = name.partition("@")
    before, out = vram_used(), []
    args = f"{BASE} {CONFIGS[name]}".split()
    with LlamaServer(files[int(which or 0)], args, limits(8, "18g")) as server:
        for key, ids in prompts.items():
            r = server.complete(ids, new)
            t = r["timings"]
            assert t["prompt_n"] == len(ids) and t["predicted_n"] == new, t
            ms = {"prompt_ms": t["prompt_per_token_ms"], "ms": t["predicted_per_token_ms"]}
            out.append({"name": key, **ms, "text": r["content"]})
        used = vram_used() - before
        return out, used, server.stop()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gguf", nargs="+")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--only", default="ours,llama-cache,llama-static,llama-cmoe,llama-cpu")
    p.add_argument("--tokens", type=int, default=200)
    a = p.parse_args()

    prompts = recorded_prompts()
    (ROOT / ".max-cache").mkdir(exist_ok=True)
    (ROOT / ".max-cache/prompts.json").write_text(json.dumps(prompts))  # /cache in the container
    runs = {k: [] for k in a.only.split(",")}
    for n, k in in_turn(list(runs), a.rounds):
        if k in OURS:
            out, log = ours(OURS[k]), ""
            extra = f"hit rate {mean(x['hit'] for x in out):.1%}"
        else:
            out, used, log = llama(k, a.gguf, prompts, a.tokens)
            extra = f"VRAM +{used} MiB"
        runs[k].append(mean(x["ms"] for x in out))
        read = mean(x["prompt_ms"] for x in out[1:])
        print(
            f"round {n + 1} {k:13s} {runs[k][-1]:6.1f} ms/token  prompt {read:6.1f} ms/token  {extra}",
            flush=True,
        )
        if n == 0:
            for line in cache_report(log) + ([repr(out[0]["text"][:110])] if "text" in out[0] else []):
                print("    " + line)
    print("\n" + f"{'':14s}mean ms/token   each round")
    for k, ms in runs.items():
        print(f"{k:14s}{mean(ms):8.1f}        {'  '.join(f'{x:.1f}' for x in ms)}")


main()
