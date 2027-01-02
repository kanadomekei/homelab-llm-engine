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

What takes long comes late: first the texts, then the graph, in some seconds. The graph knows which weights it needs, in which shape and type,
so each is compared when it is read. The compiler comes last.
"""

import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

os.environ.setdefault(
    "CUDA_DEVICE_ORDER", "PCI_BUS_ID"
)  # as the engine counts GPUs (engine/device/), before MAX looks for them

from models import definition_of
from models.agreed import AGREED
from models.gguf.file import GGUF
from models.saving.about import about, bytes_on_disk, file_sizes, memories
from models.saving.graph import operations_in, save_graph
from models.saving.sources import model_sources, number_of, text_sources, tools
from models.saving.tokens import save_chat, save_tokens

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


# All together


def save_text(meta, out):
    about = save_tokens(meta, Pieces(out / "tokens.bin"))
    (out / "tokens.json").write_text(json.dumps(about, ensure_ascii=False))
    save_chat(meta, out / "chat.json")


def put_in_place(new, out, files):
    """Moves the finished files to where the engine looks for them. While they are moved, the folder counts as not complete."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "ready.json").unlink(missing_ok=True)
    if (
        "graph.mef" in files
    ):  # another graph may need another part of the GPU's memory: the CLI has that measured next
        (out / "measured.json").unlink(missing_ok=True)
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
    made = definition_of(path)(path, fp8_kv=bool(settings))
    f = made.file
    save_text(f.meta, new)
    whole = made.whole()
    graph = made.traced(whole).graph
    sources = model_sources(operations_in(graph))

    print("reading the weights", flush=True)
    weights, pieces = made.read(whole), Pieces(new / "weights.bin")
    for name, a in weights.items():
        pieces.add(name, a)
    pieces.file.close()
    places = {name: at for name, (at, _) in pieces.at.items()}
    weight_bytes = sum(a.nbytes for a in weights.values())
    weights.clear()

    sizes = file_sizes(f)
    identity = number_of(json.dumps((sources, tools(), sizes, memories(made.c))).encode())
    model = about(made, places, weight_bytes, identity)
    (new / "model.json").write_text(json.dumps(asdict(model), ensure_ascii=False))
    for what, names in zip(("settings", "weights"), f.unread()):
        if names:
            print(f"{what} in the model's file that nothing here reads: {', '.join(names)}", flush=True)

    print("compiling", flush=True)
    save_graph(made, graph, new / "graph.mef")
    ready = {
        "version": VERSION,
        "ram": round((sum(sizes) - bytes_on_disk(model.pairs, f)) / 1e9),  # GB that can come to lie there
        "fp8_kv": made.c.fp8_kv,
        "sources": {"model": sources, "text": text_sources()},
        "tools": tools(),
    }
    (new / "ready.json").write_text(json.dumps(ready))
    put_in_place(new, out, (*MODEL_FILES, *TEXT_FILES))
    print(f"ready: {out}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
