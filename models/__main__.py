"""Prepares a model once, so that the engine can run it without Python. Usage: python -m models MODEL.gguf OUT_DIR [--fp8-kv]    (pixi run prepare does it)

Python and MAX's Python library are good at putting a model together from parts, and that is all they do here. OUT_DIR gets

    graph.mef      the model as a compiled graph, with our GPU operations in it. How many experts are in VRAM, and how long a
                   conversation can be, stay open.
    weights.bin    all weights but the experts and the word table, which the engine reads from the model's own file
    tokens.bin     what turns text into tokens and back
    model.json     sizes, where everything is, and the chat template as a tree that needs no parsing any more
    ready.json     what the server wants to know before it starts the engine. It comes last: without it the folder is not complete

Everything is made in a folder beside OUT_DIR and takes the old files' place at the end. Until then the old ones can be used.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from max.engine import InferenceSession

from models import model_class
from models.shared.borrowed import BUILT_FOR, CHUNK, memory_of
from models.shared.gguf import TYPES
from models.shared.modules import expert_shapes
from models.shared.sources import sources
from models.shared.tokens import save_tokens

VERSION = 3  # of these files; the same as in engine/runtime/model.mojo and server/src/prepared.rs
FILES = "graph.mef", "weights.bin", "tokens.bin", "model.json", "ready.json"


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


def put_in_place(new, out):
    """Moves the finished files to where the engine looks for them. While they are moved, the folder counts as not complete."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "ready.json").unlink(missing_ok=True)
    for name in FILES:
        (new / name).rename(out / name)
    new.rmdir()


def main(path, out, *settings):
    if settings not in ((), ("--fp8-kv",)):
        raise SystemExit(__doc__)
    out = Path(out)
    new = out.with_name(out.name + ".new")
    if new.exists():  # from a time when this was interrupted
        shutil.rmtree(new)
    new.mkdir(parents=True)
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
    memories = [memory_of(c, l, BUILT_FOR, CHUNK) for l in range(len(c.fixed))]
    about |= {
        "version": VERSION,
        "file_sizes": sizes,
        "chunk": CHUNK,
        "layers": c.layers,
        "dim": c.dim,
        "vocab": c.vocab,
        "experts": c.experts,
        "window": c.window,
        "near": [bool(n) for n in c.near],
        "fp8_kv": e.fp8_kv,
        # [keys and values, positions, heads, numbers of a head], with 0 positions where they grow with the conversation
        "memories": [
            shape if len(shape) == 1 else [2, shape[1] if c.near[l] else 0, *shape[2:]]
            for l, (_, shape) in enumerate(memories)
        ],
        "working": e.working,
        "words": tensor("token_embd.weight"),
        "words_scale": float(e.words_scale),
        "pairs": pairs,
        "expert_shapes": [list(s) for s in expert_shapes(c)],
        "expert_files": [
            [[tensor(n) for n in names] for names in e.expert_files(l)] for l in range(c.layers)
        ],
        "tokens": save_tokens(f.meta, Pieces(new / "tokens.bin")),
    }
    ready = {
        "version": VERSION,
        "ram": round((sum(sizes) - on_disk) / 1e9),  # GB that can come to lie there
        "fp8_kv": e.fp8_kv,
        "sources": sources(),
    }
    # a changed source makes this another model: conversations on the SSD belong to one of them
    about["sources"] = ready["sources"]
    (new / "model.json").write_text(json.dumps(about, ensure_ascii=False))
    (new / "ready.json").write_text(json.dumps(ready))
    put_in_place(new, out)
    print(f"ready: {out}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
