"""Compares this project's engine with llama.cpp on the same prompts, one after the other, several rounds.

Usage: llama_cpp.py GGUF... [--rounds N] [--only NAME,...] [--tokens N]    (uses the llama.cpp in the llama-swap image)
With several files, NAME@1 means the second one. For 8 bits: llama_cpp.py Q8.gguf EXPERTS-ONLY-Q8.gguf --only ours-8,llama-gpu,ours-8e,llama-gpu@1
"""
import argparse, json, os, re, statistics as st, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IMAGE = "ghcr.io/mostlygeek/llama-swap@sha256:830d4c5f371f23cab1ea785be3696a8384b4ff24aaa355dc385d74316321bb3f"   # llama.cpp build 13597
LLAMA = os.environ.get("LLAMA_CONTAINER", "docker")               # the command that has the image: docker, or a podman wrapper
PORT, NAME = 18099, "llama-compare"
OURS = {"ours": "16", "ours-8": "8", "ours-8e": "8/16"}         # 8e: only the experts in 8 bits
BASE = "-c 512 -np 1 -b 512 -t 8 -fit off --no-webui -lv 4".split()
CONFIGS = {                                                   # 7103 MiB = 37 slots x 16 layers x 12.6 MB, as in our pool
    "llama-cache": "-ngl all -cmoe --moe-cache-mib 7103 -lm none",
    "llama-static": "-ngl all -ncmoe 7 -lm none",              # 9 whole layers of experts in VRAM: 7.2 GB
    "llama-cmoe": "-ngl all -cmoe -lm none",                   # every expert on the CPU
    "llama-gpu": "-ngl all -lm none",                          # everything in VRAM: only fits in 8 bits
    "llama-cpu": "-ngl 0 -lm none --device none",
}
p = argparse.ArgumentParser(); p.add_argument("gguf", nargs="+"); p.add_argument("--rounds", type=int, default=2)
p.add_argument("--only", default="ours,llama-cache,llama-static,llama-cmoe,llama-cpu"); p.add_argument("--tokens", type=int, default=200); a = p.parse_args()

ref, at = lambda n: np.load(ROOT / f"data/reference/{n}.npy"), 0; ids = ref("ids"); prompts = {}
for q, n in zip(json.loads((ROOT / "tests/prompts.json").read_text()), ref("lengths")):
    k = int(np.load(ROOT / f"data/traces/{q['id']}.npz")["prompt_tokens"]); prompts[q["id"]] = ids[at:at + k].tolist(); at += n
(ROOT / ".max-cache").mkdir(exist_ok=True); (ROOT / ".max-cache/prompts.json").write_text(json.dumps(prompts))
vram = lambda: int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]))

def ours(bits):
    r = subprocess.run([ROOT / "run.sh", "benchmarks/ours.py", "data/models/olmoe", "/cache/prompts.json", bits], capture_output=True, text=True, timeout=900)
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    if not line: sys.exit(r.stdout[-2000:] + r.stderr[-2000:])
    return json.loads(line[0][7:]), None, ""

def llama(name):
    name, _, which = name.partition("@"); args = CONFIGS[name]
    gguf = Path(a.gguf[int(which or 0)]).resolve(); before = vram()
    subprocess.run([LLAMA, "run", "-d", "--no-healthcheck", "--name", NAME, "--device", "nvidia.com/gpu=all", "-p", f"127.0.0.1:{PORT}:8080", "--cpus", "8",
                    "--cpu-shares", "512", "--memory", "18g", "--memory-swap", "18g", "--ulimit", "memlock=-1", "-v", f"{gguf}:/m.gguf:ro",
                    "--entrypoint", "/app/llama-server", IMAGE, "-m", "/m.gguf", "--host", "0.0.0.0", *BASE, *args.split()], check=True, capture_output=True)
    try:
        for _ in range(400):
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
            except OSError:
                if not subprocess.check_output([LLAMA, "ps", "-q", "--filter", f"name={NAME}"]):
                    sys.exit("llama-server stopped: " + subprocess.run([LLAMA, "logs", "--tail", "15", NAME], capture_output=True, text=True).stderr)
                time.sleep(1)
        out = []
        for name, x in prompts.items():
            body = {"prompt": x, "n_predict": a.tokens, "temperature": 0, "ignore_eos": True, "cache_prompt": False}
            q = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(q, timeout=600).read()); t = r["timings"]
            assert t["prompt_n"] == len(x) and t["predicted_n"] == a.tokens, t
            out.append({"name": name, "prompt_ms": t["prompt_per_token_ms"], "ms": t["predicted_per_token_ms"], "text": r["content"]})
        used = vram() - before
        subprocess.run([LLAMA, "stop", "-t", "30", NAME], capture_output=True)      # a clean stop prints the cache statistics
        r = subprocess.run([LLAMA, "logs", NAME], capture_output=True, text=True); log = r.stdout + r.stderr
    finally:
        subprocess.run([LLAMA, "rm", "-f", NAME], capture_output=True)
    return out, used, log

runs = {k: [] for k in a.only.split(",")}
for n in range(a.rounds):
    for k in (list(runs) if n % 2 == 0 else list(runs)[::-1]):       # reverse the order every other round
        out, used, log = ours(OURS[k]) if k.startswith("ours") else llama(k); runs[k].append(out)
        extra = "hit rate %.1f%%" % (100 * st.mean(x["hit"] for x in out)) if k.startswith("ours") else f"VRAM +{used} MiB"
        print(f"round {n + 1} {k:13s} {st.mean(x['ms'] for x in out):6.1f} ms/token  prompt {st.mean(x['prompt_ms'] for x in out[1:]):6.1f} ms/token  {extra}", flush=True)
        for l in log.splitlines():
            if n == 0 and re.search(r"MoE cache size|within the graph|hit rate|not cached|MoE cache is disabled|slots \(", l): print("    " + l.strip()[:200])
        if n == 0 and "text" in out[0]: print("    " + repr(out[0]["text"][:110]))
print("\n" + f"{'':14s}mean ms/token   each round")
for k, v in runs.items():
    m = [st.mean(x["ms"] for x in r) for r in v]; print(f"{k:14s}{st.mean(m):8.1f}        {'  '.join(f'{x:.1f}' for x in m)}")
