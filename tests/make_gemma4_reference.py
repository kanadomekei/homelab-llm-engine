"""Records llama.cpp's answers to the test prompts, with the 20 likeliest tokens at every step, for tests/gemma4.py.

It runs its own llama.cpp (the chat server's image) for a minute or two, with about 7 GB of VRAM. The K/V cache is not rounded.
Usage: make_gemma4_reference.py GGUF OUT.json [new_tokens] [long]    (LLAMA_CONTAINER: the command to use instead of docker)
`long` takes five prompts of 800 to 3,000 tokens instead, cut from old versions of this repository's own files.
"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

IMAGE = "ghcr.io/mostlygeek/llama-swap@sha256:830d4c5f371f23cab1ea785be3696a8384b4ff24aaa355dc385d74316321bb3f"
LLAMA, NAME, PORT = os.environ.get("LLAMA_CONTAINER", "docker"), "llama-reference", 18098
gguf, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]); new = int(sys.argv[3]) if len(sys.argv) > 3 else 128


def ask(path, body):
    q = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(q, timeout=600).read())


def long_prompts():
    sys.path[0] = str(Path(__file__).resolve().parents[1])
    from engine.gguf import GGUF
    from engine.tokenizer import GemmaTokenizer
    chat = GemmaTokenizer(GGUF(gguf).meta).chat; old = lambda name: subprocess.run(["git", "-C", sys.path[0], "show", "7886649:" + name], capture_output=True, text=True, check=True).stdout
    notes, code = old("NOTES.md"), old("stage1/kernels/expert_cache.mojo"); ja, en = "次の文書の大事な点を3つにまとめてください。\n\n", "Explain what this code does.\n\n"
    for name, ask_for, text, n in (("ja_900", ja, notes, 900), ("code_900", en, code, 900), ("ja_notes_1500", ja, notes, 1500), ("code_1500", en, code, 1500), ("ja_notes_3000", ja, notes[9000:] + notes, 3000)):
        while (have := len(chat(ask_for + text))) > n: text = text[:int(len(text) * n / have * 0.995)]
        yield {"id": name, "text": ask_for + text}


subprocess.run([LLAMA, "run", "-d", "--no-healthcheck", "--name", NAME, "--device", "nvidia.com/gpu=all", "-p", f"127.0.0.1:{PORT}:8080", "--cpus", "6", "--cpu-shares", "512",
                "--memory", "20g", "--memory-swap", "20g", "--ulimit", "memlock=-1", "-v", f"{gguf}:/m.gguf:ro", "--entrypoint", "/app/llama-server", IMAGE, "-m", "/m.gguf", "--host", "0.0.0.0",
                *"-ngl all -cmoe --moe-cache-mib 3713 -lm none -b 2048 -ub 2048 --ctx-size 4096 --parallel 1 --jinja --no-webui".split()], check=True, capture_output=True)
try:
    for _ in range(400):
        try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
        except OSError:
            if not subprocess.check_output([LLAMA, "ps", "-q", "--filter", f"name={NAME}"]): sys.exit("llama-server stopped: " + subprocess.run([LLAMA, "logs", "--tail", "15", NAME], capture_output=True, text=True).stderr)
            time.sleep(1)
    rows = []
    for p in long_prompts() if sys.argv[4:] == ["long"] else json.loads((Path(__file__).parent / "prompts.json").read_text()):
        text = ask("/apply-template", {"messages": [{"role": "user", "content": p["text"]}]})["prompt"]
        ids = ask("/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
        r = ask("/completion", {"prompt": ids, "n_predict": new, "temperature": 0, "n_probs": 20, "ignore_eos": True, "cache_prompt": False})
        steps = r["completion_probabilities"]; rows.append({"id": p["id"], "text": text, "prompt": ids, "ids": [s["id"] for s in steps], "top": [[[t["id"], t["logprob"]] for t in s["top_logprobs"]] for s in steps]})
        print(f"{p['id']:12s} {len(ids):4d} + {len(steps)} tokens, {r['timings']['predicted_per_token_ms']:.1f} ms a token: {r['content'][:70]!r}", flush=True)
finally:
    subprocess.run([LLAMA, "rm", "-f", NAME], capture_output=True)
out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(rows))
