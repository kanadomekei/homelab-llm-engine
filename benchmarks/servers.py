"""Times any server with OpenAI's API as its user sees it: seconds to the first word, and milliseconds a token after it.

Usage: pixi run bench [URL] [KEY] [ROUNDS] [OUT.json]        without a URL, our own server: http://127.0.0.1:8090/v1

Every server gets the same texts in the same order: this repository's documents and code as they were in one commit. The time at the
beginning is new in every round, so nothing can be reused, except where a conversation goes on: not even by a server that keeps what
it has read on the disk, as Strata does.
"""

import json
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

COMMIT = "bd125a3"
FILES = """README.md docs/gemma4.md engine/server.py docs/speed.md engine/engine.py docs/mojo-max.md engine/models/gemma4.py
docs/experiments.md engine/tokenizer.py docs/mojo-max-features.md engine/borrowed.py docs/max-model.md docs/gpt-oss.md""".split()
LENGTHS = 300, 2500, 9000, 22000, 45000, 70000  # characters
ANSWER = 200  # tokens
ASK = "\n\nここまでの文書の内容を、日本語で詳しく説明してください。"

url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8090/v1").rstrip("/")
key = sys.argv[2] if len(sys.argv) > 2 else "none"
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
started = time.time_ns()
text = "\n".join(subprocess.check_output(["git", "show", f"{COMMIT}:{f}"], text=True) for f in FILES)


def post(messages, **more):
    """The server's answer: seconds to the first word, milliseconds a token after it, usage, and the text."""
    body = {"model": model, "messages": messages, "max_tokens": ANSWER, "temperature": 0, "stream": True}
    body |= {"stream_options": {"include_usage": True}} | more
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    start, first, last, usage, said = (
        time.perf_counter(),
        None,
        None,
        None,
        {"content": "", "reasoning_content": ""},
    )
    with urllib.request.urlopen(
        urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), headers), timeout=600
    ) as r:
        for line in r:
            if not line.startswith(b"data: {"):
                continue
            piece = json.loads(line[6:])
            usage = piece.get("usage") or usage
            for choice in piece.get("choices", []):
                for kind in said:
                    if new := choice["delta"].get(kind):
                        last = time.perf_counter()
                        first = first or last
                        said[kind] += new
    return (
        first - start,
        (last - first) * 1e3 / max(usage["completion_tokens"] - 1, 1),
        usage,
        said["content"],
    )


def beginning(n, number):
    return [{"role": "user", "content": f"[{started} {number}]\n{text[:n]}{ASK}"}]


listed = json.load(
    urllib.request.urlopen(
        urllib.request.Request(url + "/models", headers={"Authorization": f"Bearer {key}"})
    )
)
model = listed["data"][0]["id"]
print(model, flush=True)
post(beginning(2000, "warm-up"))
seen = {}


def note(name, tokens, first, each, read):
    seen.setdefault(name, []).append((tokens, first, each, read))


for i in range(rounds):
    for n in LENGTHS:
        try:
            first, each, usage, _ = post(beginning(n, 1000 * i + n))
        except urllib.error.HTTPError as e:  # more tokens than the server has room for
            print(f"{n} characters refused: {e.read()[:300]}", flush=True)
            continue
        tokens = usage["prompt_tokens"]
        note(f"new text, {n} characters", tokens, first, each, tokens)
    # a conversation goes on; then another one comes between
    talk = beginning(22000, f"talk {i}")
    for name in ("", "the same conversation goes on", "back after another conversation"):
        if name.startswith("back"):
            post(beginning(9000, f"between {i}"))
        first, each, usage, said = post(talk)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        if name:
            note(name, usage["prompt_tokens"], first, each, usage["prompt_tokens"] - cached)
        talk = [
            *talk,
            {"role": "assistant", "content": said or "はい。"},
            {"role": "user", "content": "その中で一番大事な点を1つだけ、短く教えてください。"},
        ]

print(
    f"{'':42s} {'tokens':>7s} {'to read':>7s} {'first word':>11s} {'ms/token read':>14s} {'ms/token written':>17s}"
)
out = {}
for name, rows in seen.items():
    tokens, first, each, read = (statistics.median(column) for column in zip(*rows))
    spread = f"({min(r[2] for r in rows):.1f}-{max(r[2] for r in rows):.1f})"
    out[name] = {"tokens": tokens, "read": read, "first": first, "each": each, "rows": rows}
    print(
        f"{name:42s} {tokens:7.0f} {read:7.0f} {first:9.2f} s {first * 1e3 / max(read, 1):14.3f} {each:8.1f} {spread}",
        flush=True,
    )
if len(sys.argv) > 4:
    json.dump({"model": model, "results": out}, open(sys.argv[4], "w"), ensure_ascii=False, indent=1)
