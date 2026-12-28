"""Prepares a model once, so that the engine can run it without Python. Usage: python -m models MODEL.gguf OUT_DIR [--fp8-kv | --only-text]    (pixi run prepare does it)

Python and MAX's Python library are good at putting a model together from parts, and that is all they do here. OUT_DIR gets

    graph.mef      the model as a compiled graph, with our GPU operations in it. How many experts are in VRAM, and how long a
                   conversation can be, stay open.
    weights.bin    all weights but the experts and the word table, which the engine reads from the model's own file
    model.json     sizes, and where everything is
    tokens.bin     what turns text into tokens and back
    tokens.json    where that is in tokens.bin, and how the model ends its answers
    chat.json      the chat template, with which the CLI makes one text of a conversation
    ready.json     what the CLI wants to know before it starts the engine. It comes last: without it the folder is not complete

Everything is made in a folder beside OUT_DIR and takes the old files' place at the end. Until then the old ones can be used. With --only-text,
the last three and ready.json are made again, and the rest stays.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from max.engine import InferenceSession

from models import model_class
from models.shared.agreed import AGREED
from models.shared.gguf import GGUF, TYPES
from models.shared.model import CHUNK
from models.shared.modules import expert_shapes
from models.shared.sources import model_sources, number_of, text_sources, tools
from models.shared.tokens import save_chat, save_tokens

VERSION = AGREED["prepared"]  # of these files
TEXT_FILES = "tokens.bin", "tokens.json", "chat.json"
MODEL_FILES = "graph.mef", "weights.bin", "model.json"


class Pieces:
    """One file with many arrays in it, each at a multiple of 64 bytes."""

    def __init__(self, path):
        self.file, self.at = open(path, "wb"), {}

    def add(self, name, a):
        a = np.ascontiguousarray(a)
        self.file.write(bytes(-self.file.tell() % 64))
        self.at[name] = [self.file.tell(), a.size]
        self.file.write(memoryview(a).cast("B") if a.size else b"")


# The graph


def save_graph(e, weights, out):
    """Compiles the model, which needs its weights in VRAM once."""
    compiled, usual = [], InferenceSession.compile

    def compile(self, *a, **k):  # a module does not hand out what it compiled: catch it on its way
        compiled.append(usual(self, *a, **k))
        return compiled[-1]

    InferenceSession.compile = compile
    try:
        e.compile(weights)
    finally:
        InferenceSession.compile = usual
    compiled[-1].export_mef(out)


# All together


def save_text(meta, out):
    about = save_tokens(meta, Pieces(out / "tokens.bin"))
    (out / "tokens.json").write_text(json.dumps(about, ensure_ascii=False))
    save_chat(meta, out / "chat.json")


def put_in_place(new, out, files):
    """Moves the finished files to where the engine looks for them. While they are moved, the folder counts as not complete."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "ready.json").unlink(missing_ok=True)
    for name in (*files, "ready.json"):
        (new / name).rename(out / name)
    new.rmdir()


def main(path, out, *settings):
    if settings not in ((), ("--fp8-kv",), ("--only-text",)):
        raise SystemExit(__doc__)
    out = Path(out)
    new = out.with_name(out.name + ".new")
    if new.exists():  # from a time when this was interrupted
        shutil.rmtree(new)
    new.mkdir(parents=True)
    if settings == ("--only-text",):
        ready = json.loads((out / "ready.json").read_text())
        save_text(GGUF(path).meta, new)
        ready["sources"]["text"] = text_sources()
        (new / "ready.json").write_text(json.dumps(ready))
        put_in_place(new, out, TEXT_FILES)
        print(f"ready: {out}", flush=True)
        return
    e = model_class(path)()
    e.fp8_kv = bool(settings)
    e.open(path)
    f, c = e.file, e.c
    print("reading the weights", flush=True)
    weights, pieces = e.weights(), Pieces(new / "weights.bin")
    for name, a in weights.items():
        pieces.add(name, a)
    pieces.file.close()
    about = {"weights": {name: at for name, (at, _) in pieces.at.items()}}
    about["weight_bytes"] = sum(a.nbytes for a in weights.values())
    print("compiling", flush=True)
    save_graph(e, weights, new / "graph.mef")

    def tensor(name):
        shape, kind, *_ = f.at[name]
        part, at = f.place(name)
        return {"file": part, "at": at, "rows": int(np.prod(shape[:-1])), "columns": shape[-1], "kind": kind}

    sizes = [Path(p.path).stat().st_size for p in f.parts]
    pairs = e.pairs(tensor)  # its table stays on the disk
    on_disk = 0
    if pairs:
        _, block, size = TYPES[pairs["table"]["kind"]]
        on_disk = pairs["table"]["rows"] * pairs["table"]["columns"] // block * size
    about |= {
        "version": VERSION,
        "file_sizes": sizes,
        "chunk": CHUNK,
        "layers": c.layers,
        "dim": c.dim,
        "vocab": c.vocab,
        "experts": c.experts,
        "window": c.window,
        # [keys and values, positions, heads, numbers of a head], or how many numbers
        "memories": [memory.about(c, CHUNK) for memory in c.memories],
        "working": e.working,
        "words": tensor("token_embd.weight"),
        "words_scale": float(e.words_scale),
        "pairs": pairs,
        "expert_shapes": [[list(s) for s in expert_shapes(c, l)] for l in range(c.without, c.layers)],
        "expert_files": [
            [[tensor(n) for n in names] for names in e.expert_files(l)] for l in range(c.layers)
        ],
    }
    ready = {
        "version": VERSION,
        "ram": round((sum(sizes) - on_disk) / 1e9),  # GB that can come to lie there
        "fp8_kv": e.fp8_kv,
        "sources": {"model": model_sources(), "text": text_sources()},
        "tools": tools(),
    }
    # a change in these makes this another model: conversations on the SSD belong to one of them
    same = ready["sources"]["model"], ready["tools"], sizes, about["memories"]
    about["identity"] = number_of(json.dumps(same).encode())
    (new / "model.json").write_text(json.dumps(about, ensure_ascii=False))
    save_text(f.meta, new)
    (new / "ready.json").write_text(json.dumps(ready))
    put_in_place(new, out, (*MODEL_FILES, *TEXT_FILES))
    print(f"ready: {out}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
