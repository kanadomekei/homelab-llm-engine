"""Compares our Gemma 4 with llama.cpp: the same prompts and file, expert caches of the same size, in turn.

Usage: gemma4.py GGUF [rounds] [new_tokens] [prompts]    (outside the container; prompts: data/gemma4/reference.json, or reference_long.json for reading speed; LLAMA_CONTAINER as in llama_cpp.py)
"""
import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; REF = sys.argv[4] if len(sys.argv) > 4 else "data/gemma4/reference.json"
rows = json.loads((ROOT / REF).read_text()); LONG = max(len(r["prompt"]) for r in rows) > 1000; SLOTS, LEN = (72, 3200) if LONG else (76, 2048)
MIB = SLOTS * 30 * 3345408 // 2**20 + 1                        # the same room for experts as our slots
IMAGE = "ghcr.io/mostlygeek/llama-swap@sha256:830d4c5f371f23cab1ea785be3696a8384b4ff24aaa355dc385d74316321bb3f"   # llama.cpp build 13597
LLAMA, NAME, PORT = os.environ.get("LLAMA_CONTAINER", "docker"), "llama-compare", 18099


def ours(gguf, new):
    """Runs inside the container."""
    sys.path[0] = str(ROOT)
    from engine.engine import CPU, np
    from engine.models.gemma4 import Gemma4
    e = Gemma4(gguf, SLOTS, LEN, log=lambda *a: None); out = []; host = lambda b: b.to(CPU()).to_numpy().item()
    for r in rows:
        n = len(r["prompt"]); t = time.perf_counter(); token = host(e.prefill(r["prompt"])[0]); first = time.perf_counter() - t; a = e.counters(); t = time.perf_counter()
        for i in range(new - 1): token = host(e.step([token], n + i)[1])
        ms = (time.perf_counter() - t) * 1e3 / (new - 1); b = e.counters(); out.append({"id": r["id"], "prompt_ms": first * 1e3 / n, "ms": ms, "hit": float(1 - (b[1] - a[1]) / (b[0] - a[0]))})
    print("RESULT " + json.dumps(out))


def llama(gguf, new):
    """Its own server, so the chat server is left alone. The clean stop makes it print the cache's hit rate."""
    run = lambda *a: subprocess.run([LLAMA, *a], capture_output=True, text=True)
    r = run("run", "-d", "--no-healthcheck", "--name", NAME, "--device", "nvidia.com/gpu=all", "-p", f"127.0.0.1:{PORT}:8080", "--cpus", "8", "--cpu-shares", "512", "--memory", "20g", "--memory-swap", "20g",
            "--ulimit", "memlock=-1", "-v", f"{gguf}:/m.gguf:ro", "--entrypoint", "/app/llama-server", IMAGE, "-m", "/m.gguf", "--host", "0.0.0.0",
            *f"-ngl all -cmoe --moe-cache-mib {MIB} -lm none -c {LEN} -np 1 -b {2048 if LONG else 512} -ub {2048 if LONG else 512} -t 8 -fit off --no-webui -lv 4".split())
    if r.returncode: sys.exit(r.stderr)
    try:
        for _ in range(400):
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
            except OSError:
                if not run("ps", "-q", "--filter", f"name={NAME}").stdout: sys.exit("llama-server stopped: " + run("logs", "--tail", "15", NAME).stderr)
                time.sleep(1)
        out = []
        for r in rows:
            body = {"prompt": r["prompt"], "n_predict": new, "temperature": 0, "ignore_eos": True, "cache_prompt": False}
            q = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
            t = json.loads(urllib.request.urlopen(q, timeout=600).read())["timings"]; out.append({"id": r["id"], "prompt_ms": t["prompt_per_token_ms"], "ms": t["predicted_per_token_ms"]})
        run("stop", "-t", "30", NAME); r = run("logs", NAME); rate = re.findall(r"hit rate\D*([\d.]+)", r.stdout + r.stderr)
    finally: run("rm", "-f", NAME)
    return out, (f"{rate[-1]}%" if rate else "unknown")


if sys.argv[-1] == "inside": ours(sys.argv[1], int(sys.argv[3])); sys.exit()
gguf = Path(sys.argv[1]).resolve(); rounds, new = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((2, 2), (3, 200))); mean = lambda out, k: sum(x[k] for x in out) / len(out)
for n in range(rounds):
    for name in ("ours", "llama.cpp") if n % 2 == 0 else ("llama.cpp", "ours"):
        if name == "ours":
            r = subprocess.run([ROOT / "run.sh", "benchmarks/gemma4.py", f"/models/{gguf.name}", "1", str(new), REF, "inside"], capture_output=True, text=True, env=os.environ | {"MODELS": str(gguf.parent)}); line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
            if not line: sys.exit(r.stderr[-1500:])
            out = json.loads(line[0][7:]); hit = f"{mean(out, 'hit'):.1%}"
        else: out, hit = llama(gguf, new)
        print(f"round {n + 1} {name:9s} {mean(out, 'ms'):5.1f} ms a token (" + " ".join(f"{x['ms']:.1f}" for x in out) + f"), prompt {mean(out, 'prompt_ms'):.2f} ms a token (" + " ".join(f"{x['prompt_ms']:.2f}" for x in out) + f"), hit rate {hit}", flush=True)
