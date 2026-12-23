"""Asks chat models the same six questions, checks what can be checked, and saves the full answers.

Usage: answers.py OUT_DIR NAME=GGUF[:cache|:gpuN][:CTX][:QUESTION+QUESTION...] ...     (own container, one model at a time; the chat server is left alone)
"cache" uses llama.cpp's expert cache (MoE models only); "gpuN" puts N layers in VRAM (all without N); otherwise --fit. The first shard is enough for a split GGUF.
"""
import json, re, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT, NAME, LIMIT = 18099, "llama-compare", 6000
IMAGE = "ghcr.io/mostlygeek/llama-swap:cuda@sha256:830d4c5f371f23cab1ea785be3696a8384b4ff24aaa355dc385d74316321bb3f"
DIGITS = sum(sum(map(int, str(n))) % 10 == 0 for n in range(1, 1001))
CODE_TEST = """
assert merge([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge([[1,4],[4,5]]) == [[1,5]]
assert merge([]) == []
assert merge([[5,6],[1,10],[2,3]]) == [[1,10]]
x = [[3,4],[1,2]]; merge(x); assert x == [[3,4],[1,2]]
print("ok")
"""


def runs(text):
    """Runs the last Python block of an answer in a container without network."""
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", text, re.S)
    code = next((b for b in blocks if "def merge" in b), "")
    cmd = "docker run --rm -i --network none --memory 512m --cap-drop ALL --entrypoint python3 searxng/searxng -I -"
    try: r = subprocess.run(cmd.split(), input=code + CODE_TEST, capture_output=True, text=True, timeout=300)   # slow to start when the disk is busy
    except subprocess.TimeoutExpired: return False
    return r.stdout.strip().endswith("ok")


def bullets(text):
    lines = [re.sub(r"^\s*(?:[-*・•]|\d+[.．)])\s*", "", x).strip() for x in text.strip().splitlines() if x.strip()]
    return len(lines) == 3 and all(len(x) <= 20 for x in lines)


QUESTIONS = {
    "history": ("『方丈記』の作者、書かれた時代、冒頭の一節が表している考えを、3文以内で答えてください。", lambda t: "鴨長明" in t and "鎌倉" in t),
    "format": ("在宅勤務の利点を3つ、箇条書きで書いてください。各項目は20文字以内にし、箇条書き以外は何も書かないでください。", bullets),
    "digits": ("1から1000までの整数のうち、各位の数字の和が10の倍数になるものは何個ありますか。最後の行に「答え: 数」の形で書いてください。",
               lambda t: re.findall(r"答え[::]\s*\**\s*(\d+)", t)[-1:] == [str(DIGITS)]),
    "code": ("重なる区間をまとめるPythonの関数 merge(intervals) を書いてください。端が接する区間もまとめ、入力のリストは変更しないでください。コードは1つのコードブロックに入れてください。", runs),
    "explain": ("空が青い理由を、小学生に話すように、やさしい日本語で200字程度で説明してください。", None),
    "summary": ("次の文書の大事な点を、日本語で3つにまとめてください。\n\n" + (ROOT / "README.md").read_text()[:6000], None),
}


def ask(text):
    """Streams one answer with the usual chat sampling; stops when the model only repeats itself."""
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": LIMIT, "temperature": 1.0, "top_p": 0.95, "seed": 1, "cache_prompt": False, "stream": True, "timings_per_token": True}
    q = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    got, end, timings = {"reasoning_content": "", "content": ""}, "no end", {}
    with urllib.request.urlopen(q, timeout=600) as f:
        for n, line in enumerate(f):
            if not line.startswith(b"data: {"): continue
            r = json.loads(line[6:]); timings = r.get("timings") or timings
            for c in r.get("choices", []):
                end = c.get("finish_reason") or end
                for k in got: got[k] += c["delta"].get(k) or ""
            tail = (got["reasoning_content"] + got["content"])[-1000:]
            if n % 100 == 0 and len(tail) == 1000 and tail.count(tail[-25:]) >= 10: end = "repeats itself"; break
    return got, end, timings


def main(out, specs):
    out.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        name, rest = spec.split("=", 1); path, *opts = rest.split(":"); path = Path(path).absolute()
        ctx = next((o for o in opts if o.isdigit()), "16384")
        only = next((o.split("+") for o in opts if o.split("+")[0] in QUESTIONS), list(QUESTIONS))
        ngl = next((o for o in opts if o.startswith("gpu")), "")
        how = ["--moe-cache-fit"] if "cache" in opts else f"--fit off -ngl {ngl[3:] or 999} -ub 256".split() if ngl else ["--fit", "on"]
        t = time.time()
        subprocess.run(["docker", "run", "-d", "--name", NAME, "--device", "nvidia.com/gpu=all", "-p", f"127.0.0.1:{PORT}:8080", "--memory", "24g", "--memory-swap", "24g",
                        "-v", f"{path.parent}:/models:ro", "--entrypoint", "/app/llama-server", IMAGE, "-m", f"/models/{path.name}", "--host", "0.0.0.0",
                        *"--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --jinja --parallel 1 --no-webui -lv 4 --fit-target 200 --ctx-size".split(), ctx, *how], check=True, capture_output=True)
        rows, note, pool = [], "", ThreadPoolExecutor(1)
        try:
            while True:
                try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
                except OSError:
                    if not subprocess.check_output(["docker", "ps", "-q", "--filter", f"name={NAME}"]): note = "server stopped"; break
                    if time.time() - t > 900: note = "not ready after 900 s"; break
                    time.sleep(1)
            print(f"\n{name}: {note or f'ready in {time.time() - t:.0f}s'}; GPU used in total "
                  + subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], text=True).strip(), flush=True)
            for key, (text, check) in ({} if note else {k: QUESTIONS[k] for k in only}).items():
                s = time.time(); m, end, tm = ask(text); answer = m["content"]
                if not tm: note = f"no answer to {key}: did the server crash?"; print(f"  {note}", flush=True); break
                ok = pool.submit(check, answer) if check else None
                rows.append({"question": key, "check": ok, "finish": end, "seconds": time.time() - s, "timings": tm, "thinking": m["reasoning_content"], "answer": answer})
                print(f"  {key:8s} {tm['predicted_n']:5d} tokens {tm['predicted_per_second']:6.1f}/s  {time.time() - s:5.0f}s  prompt {tm['prompt_per_second']:.0f}/s"
                      + ("" if end == "stop" else f"  ({end})"), flush=True)
            for r in rows: r["check"] = "-" if r["check"] is None else "ok" if r["check"].result() else "NG"
            print("  checks: " + "  ".join(f"{r['question']} {r['check']}" for r in rows), flush=True)
        finally:
            subprocess.run(["docker", "stop", "-t", "20", NAME], capture_output=True)
            log = subprocess.run(["docker", "logs", NAME], capture_output=True, text=True); (out / f"{name}.log").write_text(log.stdout + log.stderr)
            subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
            (out / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str))
        if note: print((log.stdout + log.stderr)[-1200:])


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
