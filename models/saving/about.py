"""model.json: what the engine has to know of a prepared model. engine/runtime/prepared.mojo reads it."""

from dataclasses import dataclass
from pathlib import Path

from models.agreed import AGREED, FORMS
from models.graph.sizes import expert_shapes
from models.graph.whole import CHUNK, step_inputs


@dataclass
class About:
    version: int
    identity: str  # another one makes this another model: conversations on the SSD belong to one of them
    gpu: str  # the graph is compiled for it
    file_sizes: list  # of the GGUF file's parts
    weights: dict  # where each is in weights.bin
    weight_bytes: int
    inputs: list  # what a step of the graph is given, in this order
    chunk: int
    layers: int
    dim: int
    vocab: int
    window: int
    memories: list  # `Memory.about`
    words: dict  # the word table, as `tensor` below
    words_scale: float
    pairs: dict | None  # the table of what comes beside the words, which stays on the disk
    experts: int
    expert_forms: list  # of each layer that has some
    expert_shapes: list
    expert_files: list  # of every layer: both matrices' tensors


def about(definition, places, weight_bytes, identity):
    f, c = definition.file, definition.c

    def tensor(name):
        shape, kind, *_ = f.at[name]
        part, at = f.place(name)
        rows = 1
        for n in shape[:-1]:
            rows *= int(n)
        return {"file": part, "at": at, "rows": rows, "columns": shape[-1], "kind": kind}

    return About(
        version=AGREED["prepared"],
        identity=identity,
        gpu=definition.device.architecture_name,
        file_sizes=file_sizes(f),
        weights=places,
        weight_bytes=weight_bytes,
        inputs=[*step_inputs(c)],
        chunk=CHUNK,
        layers=c.layers,
        dim=c.dim,
        vocab=c.vocab,
        window=c.window,
        memories=memories(c),
        words=tensor("token_embd.weight"),
        words_scale=float(c.words_scale),
        pairs=definition.pairs(tensor),
        experts=c.experts,
        expert_forms=[c.forms[l] for l in c.with_experts],
        expert_shapes=[expert_shapes(c, l) for l in c.with_experts],
        expert_files=[
            [[tensor(n) for n in names] for names in definition.expert_files(l)] for l in range(c.layers)
        ],
    )


def memories(c):
    return [memory.about(c, CHUNK) for memory in c.memories]


def file_sizes(f):
    return [Path(p.path).stat().st_size for p in f.parts]


def bytes_on_disk(pairs, f):
    """What of the file never comes to lie in RAM."""
    if not pairs:
        return 0
    table, form = pairs["table"], FORMS[f.kind("per_layer_token_embd.weight")]
    return table["rows"] * table["columns"] // form["weights"] * form["bytes"]
