"""Compares llama.cpp settings for a chat model larger than VRAM, on chat-style requests.

Usage: settings.py GGUF [--rounds N] [--only NAME,...] [--log DIR] [--image IMAGE] [--ctx N] [--margin MIB]    (own container; the chat server is left alone)
"""

import argparse
import re
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path[0] = str(ROOT)
from support.llama_server import IMAGE, LlamaServer, cache_report, in_turn, memory_limit, vram_used

BASE = "--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --jinja --parallel 1 --no-webui -lv 4"
CONFIGS = {
    "fit": "--fit on",  # fixed split, chosen by llama.cpp: the usual chat setting
    "cache": "--moe-cache-fit",  # expert cache, sized by llama.cpp (build 13368 does not have this yet)
    "manual": "-ngl all -cmoe --moe-cache-mib 3713 -lm dio -b 8192 -ub 8192",  # what --moe-cache-fit chose for Gemma 4 26B with 9.8 GB free
    "manual-none": "-ngl all -cmoe --moe-cache-mib 3713 -lm none -b 8192 -ub 8192",  # the same, loading through the page cache
}
LONG = (
    "次の文書を読んで、大事な点を5つにまとめてください。\n\n"
    + (ROOT / "README.md").read_text()
    + "".join(p.read_text() for p in sorted((ROOT / "docs").glob("*.md")))
)
PROMPTS = {
    "weekend": "週末に家でゆっくり過ごすためのアイデアを、理由も付けて教えてください。",
    "leaves": "Explain why leaves change color in autumn.",
    "code": "Write a Python function that finds the longest common subsequence of two strings, and explain it.",
    "math": "時速60kmで2時間、時速80kmで1時間半走りました。平均の速さを、考え方も含めて説明してください。",
    "long": LONG,
}
SPEEDS = "prompt_n", "prompt_per_second", "predicted_n", "predicted_per_second"


def ram_free():
    """MiB."""
    return int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) // 1024


def run(config, a):
    """Returns the results, a line about the memory, the seconds until ready, and the server's log."""
    vram, ram, out = vram_used(), ram_free(), []
    args = f"{BASE} --ctx-size {a.ctx} --fit-target {a.margin} {CONFIGS[config]}".split()
    with LlamaServer(a.gguf, args, memory_limit("22g"), command="docker", image=a.image) as server:
        for name, text in PROMPTS.items():
            body = {
                "messages": [{"role": "user", "content": text}],
                "max_tokens": 300,
                "temperature": 0,
                "ignore_eos": True,
                "cache_prompt": False,
            }
            r = server.ask("/v1/chat/completions", body)
            m = r["choices"][0]["message"]
            text = (m.get("reasoning_content") or "") + (m.get("content") or "")
            out.append({"name": name, "text": text} | {k: r["timings"][k] for k in SPEEDS})
        used = f"VRAM +{vram_used() - vram} MiB, RAM +{ram - ram_free()} MiB"
        return out, used, server.ready_in, server.stop()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gguf")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--only", default="fit,cache")
    p.add_argument("--log")
    p.add_argument("--ctx", default="32768")
    p.add_argument("--margin", default="512", help="VRAM to leave free, in MiB")
    p.add_argument("--image", default=IMAGE)
    a = p.parse_args()
    runs = {k: [] for k in a.only.split(",")}
    for n, k in in_turn(list(runs), a.rounds):
        out, used, ready, log = run(k, a)
        if a.log:
            (Path(a.log) / f"{k}-{n}.log").write_text(log)
        runs[k].append(out)
        speeds = "  ".join(f"{x['name']} {x['predicted_per_second']:.1f}" for x in out)
        long = f"long prompt {out[-1]['prompt_n']} tokens at {out[-1]['prompt_per_second']:.0f}/s"
        print(f"round {n + 1} {k:8s} {used}, ready in {ready:.0f}s; tokens/s: {speeds};  {long}", flush=True)
        if n == 0:
            for line in [*cache_report(log), repr(out[0]["text"][:120])]:
                print("    " + line)
    print("\nmean tokens/s   answers   long prompt")
    for k, rounds in runs.items():
        write = mean(x["predicted_per_second"] for out in rounds for x in out)
        read = mean(out[-1]["prompt_per_second"] for out in rounds)
        print(f"{k:14s}{write:9.1f}{read:14.0f}")


main()
