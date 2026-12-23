"""Compares llama.cpp settings for a chat model larger than VRAM, on chat-style requests.

Usage: settings.py GGUF [--rounds N] [--only NAME,...] [--log DIR] [--image IMAGE] [--ctx N] [--margin MIB]    (own container; the chat server is left alone)
"""
import argparse, json, re, statistics as st, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PORT, NAME = 18099, "llama-compare"
BASE = "--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --jinja --parallel 1 --no-webui -lv 4".split()
CONFIGS = {
    "fit": "--fit on",                                         # fixed split, chosen by llama.cpp: the usual chat setting
    "cache": "--moe-cache-fit",                                # expert cache, sized by llama.cpp (build 13368 does not have this yet)
    "manual": "-ngl all -cmoe --moe-cache-mib 3713 -lm dio -b 8192 -ub 8192",   # what --moe-cache-fit chose for Gemma 4 26B with 9.8 GB free
    "manual-none": "-ngl all -cmoe --moe-cache-mib 3713 -lm none -b 8192 -ub 8192",   # the same, loading through the page cache
}
LONG = "次の文書を読んで、大事な点を5つにまとめてください。\n\n" + (ROOT / "README.md").read_text() + "".join(p.read_text() for p in sorted((ROOT / "docs").glob("*.md")))
PROMPTS = {"weekend": "週末に家でゆっくり過ごすためのアイデアを、理由も付けて教えてください。", "leaves": "Explain why leaves change color in autumn.",
           "code": "Write a Python function that finds the longest common subsequence of two strings, and explain it.",
           "math": "時速60kmで2時間、時速80kmで1時間半走りました。平均の速さを、考え方も含めて説明してください。", "long": LONG}
p = argparse.ArgumentParser(); p.add_argument("gguf"); p.add_argument("--rounds", type=int, default=1)
p.add_argument("--only", default="fit,cache"); p.add_argument("--log"); p.add_argument("--ctx", default="32768"); p.add_argument("--margin", default="512", help="VRAM to leave free, in MiB")
p.add_argument("--image", default="ghcr.io/mostlygeek/llama-swap:cuda@sha256:830d4c5f371f23cab1ea785be3696a8384b4ff24aaa355dc385d74316321bb3f"); a = p.parse_args()
vram = lambda: int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]))

ram = lambda: int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) // 1024


def run(args, log_to):
    before, free, t = vram(), ram(), time.time()
    subprocess.run(["docker", "run", "-d", "--name", NAME, "--device", "nvidia.com/gpu=all", "-p", f"127.0.0.1:{PORT}:8080", "--memory", "22g", "--memory-swap", "22g",
                    "-v", f"{Path(a.gguf).resolve()}:/m.gguf:ro", "--entrypoint", "/app/llama-server", a.image, "-m", "/m.gguf",
                    "--host", "0.0.0.0", *BASE, "--ctx-size", a.ctx, "--fit-target", a.margin, *args.split()], check=True, capture_output=True)
    logs = lambda: (lambda r: r.stdout + r.stderr)(subprocess.run(["docker", "logs", NAME], capture_output=True, text=True))
    try:
        while time.time() - t < 400:
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
            except OSError:
                if not subprocess.check_output(["docker", "ps", "-q", "--filter", f"name={NAME}"]): sys.exit("llama-server stopped:\n" + logs()[-2500:])
                time.sleep(1)
        load, out = time.time() - t, []
        for name, text in PROMPTS.items():
            body = {"messages": [{"role": "user", "content": text}], "max_tokens": 300, "temperature": 0, "ignore_eos": True, "cache_prompt": False}
            q = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(q, timeout=600).read()); m = r["choices"][0]["message"]
            out.append({"name": name, **{k: r["timings"][k] for k in ("prompt_n", "prompt_per_second", "predicted_n", "predicted_per_second")}, "text": (m.get("reasoning_content") or "") + (m.get("content") or "")})
        used = f"VRAM +{vram() - before} MiB, RAM +{free - ram()} MiB"
        subprocess.run(["docker", "stop", "-t", "30", NAME], capture_output=True); log = logs()
    finally:
        subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    if log_to: Path(log_to).write_text(log)
    return out, used, load, log


runs = {k: [] for k in a.only.split(",")}
for n in range(a.rounds):
    for k in (list(runs) if n % 2 == 0 else list(runs)[::-1]):
        out, used, load, log = run(CONFIGS[k], a.log and Path(a.log) / f"{k}-{n}.log"); runs[k].append(out)
        print(f"round {n + 1} {k:8s} {used}, ready in {load:.0f}s; tokens/s: " + "  ".join(f"{x['name']} {x['predicted_per_second']:.1f}" for x in out)
              + f";  long prompt {out[-1]['prompt_n']} tokens at {out[-1]['prompt_per_second']:.0f}/s", flush=True)
        for l in log.splitlines():
            if n == 0 and re.search(r"MoE cache size|within the graph|hit rate|not cached|MoE cache is disabled|slots \(", l): print("    " + l.strip()[:200])
        if n == 0: print("    " + repr(out[0]["text"][:120]))
print("\nmean tokens/s   answers   long prompt")
for k, v in runs.items(): print(f"{k:14s}{st.mean(x['predicted_per_second'] for r in v for x in r):9.1f}{st.mean(r[-1]['prompt_per_second'] for r in v):14.0f}")
