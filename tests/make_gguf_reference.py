"""Records llama.cpp's answers to the test prompts, with the 20 likeliest tokens at every step, for tests/gguf_model.py.

It runs its own llama.cpp (the chat server's image) for a minute or two, with about 7 GB of VRAM (Gemma 4). The K/V cache is not rounded.
Usage: make_gguf_reference.py GGUF OUT.json [new_tokens] [long|longest]    (LLAMA_CONTAINER: the command to use instead of docker)
`long` takes five prompts of 800 to 3,000 tokens instead, cut from old versions of this repository's own files; `longest` takes three
of 8,000 to 26,000.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(ROOT)
from support.llama_server import LlamaServer, limits, room_for

ARGS = "-ngl all -cmoe --moe-cache-mib 3713 -lm none -b 2048 -ub 2048 --ctx-size {} --parallel 1 --jinja --no-webui"


def old_version(name, commit="7886649"):
    command = ["git", "-C", str(ROOT), "show", f"{commit}:{name}"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def as_chat(server, question):
    """The text the model sees for a question, and its tokens."""
    text = server.ask("/apply-template", {"messages": [{"role": "user", "content": question}]})["prompt"]
    ids = server.ask("/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
    return text, ids


def longest_prompts(server):
    """The documents and the code as they were in one commit, which are longer than any one file."""
    ja, en = "次の文書の大事な点を3つにまとめてください。\n\n", "Explain what this code does.\n\n"
    files = (
        "engine/engine.py",
        "engine/tokenizer.py",
        "engine/server.py",
        "engine/borrowed.py",
        "engine/models/gemma4.py",
    )
    documents = "README.md docs/gemma4.md docs/speed.md docs/mojo-max.md docs/experiments.md docs/max-model.md docs/gpt-oss.md"
    notes = "\n".join(old_version(f, "bd125a3") for f in documents.split())
    code = "\n".join(old_version(f, "bd125a3") for f in files)
    yield from cut(
        server,
        (("code_8000", en, code, 8000), ("ja_16000", ja, notes, 16000), ("ja_26000", ja, notes, 26000)),
    )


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
    gguf, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    new = int(sys.argv[3]) if len(sys.argv) > 3 else 128
    kind = "".join(sys.argv[4:])
    args = ARGS.format(32768 if kind == "longest" else 4096).split()
    with LlamaServer(gguf, args, limits(6, room_for(gguf)), name="llama-reference", port=18098) as server:
        if kind:
            prompts = {"long": long_prompts, "longest": longest_prompts}[kind](server)
        else:
            prompts = json.loads((ROOT / "tests/prompts.json").read_text())
        rows = [record(server, p["id"], p["text"], new) for p in prompts]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows))


main()
