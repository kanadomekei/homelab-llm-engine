"""Does the running engine's memory grow with use? Asks many questions of all lengths and watches the process.

Usage: pixi run serve MODEL --disk off    and then, in another terminal,    pixi run test-memory PORT KEY ROUNDS [short]
Without "--disk off" these questions take the place of your own conversations on the SSD, which has room for four of a model.
short: many short questions, to see small leaks. KEY: anything, if the server has none.
"""

import json
import subprocess
import sys
import urllib.request

from tests.server.common import engines, server_at

port, key, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3])


def ask(words, tokens, **more):
    body = {"max_tokens": tokens, "messages": [{"role": "user", "content": words}], **more}
    head = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    with urllib.request.urlopen(
        urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), head
        )
    ) as r:
        return json.load(r)["usage"]


def now():
    rss = {
        k: int(v.split()[0]) / 1024
        for k, v in (line.split(":", 1) for line in open(f"/proc/{pid}/status"))
        if k in ("RssAnon", "VmRSS")
    }
    vram = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    ).stdout
    return rss["RssAnon"], rss["VmRSS"], int(vram)


ask("Say OK.", 10)  # so that there is an engine
pid = engines(server_at(port))[0]
print("requests  tokens read  written   own RAM MiB   all RAM MiB   VRAM MiB")
read = written = asked = 0
for r in range(rounds + 1):
    print(f"{asked:8} {read:12} {written:8} {now()[0]:13.1f} {now()[1]:13.1f} {now()[2]:10}", flush=True)
    if r == rounds:
        break
    for i in range(80 if "short" in sys.argv else 0):
        used = ask(f"Text {r}-{i}. Say hello to bird {i}.", 10, seed=i)
        read, written, asked = read + used["prompt_tokens"], written + used["completion_tokens"], asked + 1
    for i in range(
        0 if "short" in sys.argv else 8
    ):  # new texts of 100 to 9,000 tokens, a form to keep to in two of them, words chosen by chance
        words = (
            f"Text {r}-{i}. "
            + f"The {i + r} birds of island {r} sing at {i} o'clock. " * (8 << i % 7)
            + "Tell me about them."
        )
        more = {"response_format": {"type": "json_object"}} if i % 4 == 3 else {}
        used = ask(words, 60, seed=r * 8 + i, temperature=0.8, **more)
        read, written, asked = read + used["prompt_tokens"], written + used["completion_tokens"], asked + 1
