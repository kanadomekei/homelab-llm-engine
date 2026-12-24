"""Asks chat models the same six questions, checks what can be checked, and saves the full answers.

Usage: answers.py OUT_DIR NAME=GGUF[:cache|:gpuN][:CTX][:QUESTION+QUESTION...] ...     (own container, one model at a time; the chat server is left alone)
"cache" uses llama.cpp's expert cache (MoE models only); "gpuN" puts N layers in VRAM (all without N); otherwise --fit. The first shard is enough for a split GGUF.
"""

import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[0] = str(ROOT)
from support.llama_server import LlamaServer, ServerError, memory_limit, vram_used

LIMIT = 6000  # tokens an answer may take
ARGS = "--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --jinja --parallel 1 --no-webui -lv 4 --fit-target 200"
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
    try:
        r = subprocess.run(
            cmd.split(), input=code + CODE_TEST, capture_output=True, text=True, timeout=300
        )  # slow to start when the disk is busy
    except subprocess.TimeoutExpired:
        return False
    return r.stdout.strip().endswith("ok")


def bullets(text):
    lines = [
        re.sub(r"^\s*(?:[-*・•]|\d+[.．)])\s*", "", x).strip() for x in text.strip().splitlines() if x.strip()
    ]
    return len(lines) == 3 and all(len(x) <= 20 for x in lines)


QUESTIONS = {
    "history": (
        "『方丈記』の作者、書かれた時代、冒頭の一節が表している考えを、3文以内で答えてください。",
        lambda t: "鴨長明" in t and "鎌倉" in t,
    ),
    "format": (
        "在宅勤務の利点を3つ、箇条書きで書いてください。各項目は20文字以内にし、箇条書き以外は何も書かないでください。",
        bullets,
    ),
    "digits": (
        "1から1000までの整数のうち、各位の数字の和が10の倍数になるものは何個ありますか。最後の行に「答え: 数」の形で書いてください。",
        lambda t: re.findall(r"答え[::]\s*\**\s*(\d+)", t)[-1:] == [str(DIGITS)],
    ),
    "code": (
        "重なる区間をまとめるPythonの関数 merge(intervals) を書いてください。端が接する区間もまとめ、入力のリストは変更しないでください。コードは1つのコードブロックに入れてください。",
        runs,
    ),
    "explain": ("空が青い理由を、小学生に話すように、やさしい日本語で200字程度で説明してください。", None),
    "summary": (
        "次の文書の大事な点を、日本語で3つにまとめてください。\n\n" + (ROOT / "README.md").read_text()[:6000],
        None,
    ),
}


def ask(server, text):
    """Streams one answer with the usual chat sampling; stops when the model only repeats itself."""
    body = {
        "messages": [{"role": "user", "content": text}],
        "max_tokens": LIMIT,
        "temperature": 1.0,
        "top_p": 0.95,
        "seed": 1,
        "cache_prompt": False,
        "stream": True,
        "timings_per_token": True,
    }
    got, end, timings = {"reasoning_content": "", "content": ""}, "no end", {}
    with server.open("/v1/chat/completions", body) as f:
        for n, line in enumerate(f):
            if not line.startswith(b"data: {"):
                continue
            r = json.loads(line[6:])
            timings = r.get("timings") or timings
            for choice in r.get("choices", []):
                end = choice.get("finish_reason") or end
                for k in got:
                    got[k] += choice["delta"].get(k) or ""
            tail = (got["reasoning_content"] + got["content"])[-1000:]
            if n % 100 == 0 and len(tail) == 1000 and tail.count(tail[-25:]) >= 10:
                end = "repeats itself"
                break
    return got, end, timings


class Spec:
    """One model from the command line: NAME=GGUF and its options."""

    def __init__(self, text):
        self.name, rest = text.split("=", 1)
        path, *options = rest.split(":")
        self.path = Path(path)
        ctx = next((o for o in options if o.isdigit()), "16384")
        self.questions = next(
            (o.split("+") for o in options if o.split("+")[0] in QUESTIONS), list(QUESTIONS)
        )
        gpu = next((o for o in options if o.startswith("gpu")), None)
        if "cache" in options:
            how = "--moe-cache-fit"
        elif gpu:
            how = f"--fit off -ngl {gpu[3:] or 999} -ub 256"
        else:
            how = "--fit on"
        self.args = f"{ARGS} --ctx-size {ctx} {how}".split()


def answer_all(server, questions, pool, rows):
    """Adds each answer to `rows`; the checks run on beside. Returns what went wrong, if anything."""
    for key in questions:
        text, check = QUESTIONS[key]
        start = time.time()
        got, end, timings = ask(server, text)
        took = time.time() - start
        if not timings:
            return f"no answer to {key}: did the server crash?"
        rows.append(
            {
                "question": key,
                "check": pool.submit(check, got["content"]) if check else None,
                "finish": end,
                "seconds": took,
                "timings": timings,
                "thinking": got["reasoning_content"],
                "answer": got["content"],
            }
        )
        print(
            f"  {key:8s} {timings['predicted_n']:5d} tokens {timings['predicted_per_second']:6.1f}/s  {took:5.0f}s"
            f"  prompt {timings['prompt_per_second']:.0f}/s" + ("" if end == "stop" else f"  ({end})"),
            flush=True,
        )
    return ""


def run(spec, out):
    rows, note, log = [], "", ""
    pool = ThreadPoolExecutor(1)
    try:
        with LlamaServer(spec.path, spec.args, memory_limit("24g"), command="docker", wait=900) as server:
            try:
                used = vram_used()
                print(
                    f"\n{spec.name}: ready in {server.ready_in:.0f}s; GPU used in total {used} MiB",
                    flush=True,
                )
                note = answer_all(server, spec.questions, pool, rows)
            finally:
                log = server.stop(20)
    except ServerError as e:
        note = str(e)
    finally:
        for r in rows:
            r["check"] = "-" if r["check"] is None else "ok" if r["check"].result() else "NG"
        (out / f"{spec.name}.log").write_text(log)
        (out / f"{spec.name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print("  checks: " + "  ".join(f"{r['question']} {r['check']}" for r in rows), flush=True)
    if note:
        print(f"  {spec.name}: {note[-1200:]}\n{log[-1200:]}", flush=True)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for text in sys.argv[2:]:
        run(Spec(text), folder)
