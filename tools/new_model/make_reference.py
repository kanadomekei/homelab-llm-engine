"""Records llama.cpp's answers, with the 20 likeliest tokens at every step, for test_answers.mojo and test_reuse.mojo.

Usage: pixi run reference MODEL [again]        writes data/cases/MODEL/answers.json (tools/new_model/prompts.json, 128 tokens each) and answers_long.json
(five prompts of 800 to 3,000 tokens, cut from old versions of this repository's own files in tools/texts/, 64 tokens each).

It runs llama.cpp in a container for a few minutes, with about 7 GB of VRAM (Gemma 4). The K/V cache is not rounded.
It also notes how far llama.cpp is from itself when it reads everything up to a step in one go: some models (Qwen4) change their answers
with the smallest rounding, and nobody can be asked to be nearer to llama.cpp than it is to itself. `again` keeps the answers that are
there and only notes this.
LLAMA_CONTAINER: the command to use instead of docker.
"""

import json
import sys
from pathlib import Path

from models.gguf.file import GGUF
from tools.llama_server import LlamaServer, find_model, limits, room_for

ROOT = Path(__file__).resolve().parents[2]
EVERY = 4  # one of so many steps is read again
LIKELY = -7.0  # as in test_answers.mojo

ARGS = "-ngl all -lm none -b 2048 -ub 2048 --ctx-size 4096 --parallel 1 --jinja --no-webui"
EXPERTS = " -cmoe --moe-cache-mib 3713"  # refused for a model without experts


def old_version(name):
    return (ROOT / "tools/texts" / name).read_text()


def as_chat(server, question):
    """The text the model sees for a question, and its tokens."""
    text = server.ask("/apply-template", {"messages": [{"role": "user", "content": question}]})["prompt"]
    ids = server.ask("/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
    return text, ids


def long_prompts(server):
    notes, code = old_version("notes.txt"), old_version("code.txt")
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


def wavering(server, row):
    """[step, how far the log-probabilities are apart, whether the likeliest token is the same] for some of the steps.

    `apart` as in test_answers.mojo.
    """
    out = []
    for i in range(EVERY - 1, len(row["ids"]), EVERY):
        r = server.complete(row["prompt"] + row["ids"][:i], 1, n_probs=200)
        now = [(t["id"], t["logprob"]) for t in r["completion_probabilities"][0]["top_logprobs"]]
        there, least = dict(now), now[-1][1]
        apart = [abs(there.get(t, least) - p) for t, p in row["top"][i] if p > LIKELY]
        out.append([i, sum(apart) / max(len(apart), 1), now[0][0] == row["top"][i][0][0]])
    print(f"{row['id']:12s} off from itself by {sum(o[1] for o in out) / len(out):.3f}", flush=True)
    return out


def main():
    gguf, again = find_model(sys.argv[1]), sys.argv[2:] == ["again"]
    out = ROOT / "data/cases" / gguf.stem
    out.mkdir(parents=True, exist_ok=True)
    meta = GGUF(gguf).meta
    experts = meta.get(meta["general.architecture"] + ".expert_count", 0)
    args = ARGS + (EXPERTS if experts else "")
    with LlamaServer(
        gguf, args.split(), limits(6, room_for(gguf)), name="llama-reference", port=18098
    ) as server:
        short = json.loads((ROOT / "tools/new_model/prompts.json").read_text())
        for name, prompts, new in ("answers", short, 128), ("answers_long", long_prompts(server), 64):
            file = out / f"{name}.json"
            if again:
                rows = json.loads(file.read_text())
            else:
                rows = [record(server, p["id"], p["text"], new) for p in prompts]
            for row in rows:
                row["wavering"] = wavering(server, row)
            file.write_text(json.dumps(rows))


main()
