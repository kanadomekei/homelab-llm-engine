"""Records llama.cpp's answers, with the 20 likeliest tokens at every step, for test_answers.mojo and test_reuse.mojo.

Usage: pixi run reference MODEL        writes data/cases/MODEL/answers.json (tests/prompts.json, 128 tokens each) and answers_long.json
(five prompts of 800 to 3,000 tokens, cut from old versions of this repository's own files, 64 tokens each).

It runs llama.cpp in a container for a few minutes, with about 7 GB of VRAM (Gemma 4). The K/V cache is not rounded.
LLAMA_CONTAINER: the command to use instead of docker.
"""

import json
import subprocess
import sys
from pathlib import Path

from benchmarks.llama_server import LlamaServer, find_model, limits, room_for

ROOT = Path(__file__).resolve().parents[1]

ARGS = "-ngl all -cmoe --moe-cache-mib 3713 -lm none -b 2048 -ub 2048 --ctx-size 4096 --parallel 1 --jinja --no-webui"


def old_version(name, commit="7886649"):
    command = ["git", "-C", str(ROOT), "show", f"{commit}:{name}"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def as_chat(server, question):
    """The text the model sees for a question, and its tokens."""
    text = server.ask("/apply-template", {"messages": [{"role": "user", "content": question}]})["prompt"]
    ids = server.ask("/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
    return text, ids


def long_prompts(server):
    notes, code = old_version("NOTES.md"), old_version("stage1/kernels/expert_cache.mojo")
    ja, en = "次の文書の大事な点を3つにまとめてください。\n\n", "Explain what this code does.\n\n"
    texts = (
        ("ja_900", ja, notes, 900),
        ("code_900", en, code, 900),
        ("ja_notes_1500", ja, notes, 1500),
        ("code_1500", en, code, 1500),
        ("ja_notes_3000", ja, notes[9000:] + notes, 3000),
    )
    yield from cut(server, texts)


def cut(server, texts):
    """Prompts of at most so many tokens."""
    for name, question, text, most in texts:
        while (have := len(as_chat(server, question + text)[1])) > most:
            text = text[: int(len(text) * most / have * 0.995)]
        yield {"id": name, "text": question + text}


def record(server, name, question, new):
    text, ids = as_chat(server, question)
    r = server.complete(ids, new, n_probs=20)
    steps = r["completion_probabilities"]
    speed = r["timings"]["predicted_per_token_ms"]
    print(
        f"{name:12s} {len(ids):4d} + {len(steps)} tokens, {speed:.1f} ms a token: {r['content'][:70]!r}",
        flush=True,
    )
    top = [[[t["id"], t["logprob"]] for t in s["top_logprobs"]] for s in steps]
    return {"id": name, "text": text, "prompt": ids, "ids": [s["id"] for s in steps], "top": top}


def main():
    gguf = find_model(sys.argv[1])
    out = ROOT / "data/cases" / gguf.stem
    out.mkdir(parents=True, exist_ok=True)
    with LlamaServer(
        gguf, ARGS.split(), limits(6, room_for(gguf)), name="llama-reference", port=18098
    ) as server:
        short = json.loads((ROOT / "tests/prompts.json").read_text())
        for name, prompts, new in ("answers", short, 128), ("answers_long", long_prompts(server), 64):
            rows = [record(server, p["id"], p["text"], new) for p in prompts]
            (out / f"{name}.json").write_text(json.dumps(rows))


main()
