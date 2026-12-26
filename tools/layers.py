"""Compares every layer of a model with a plain calculation of the same layer, to find where a new model goes wrong.

Usage: pixi run layers MODEL [LAYERS]        the first 8 layers, without LAYERS

Each layer gets the same input in both calculations, so one that is wrong does not make the ones after it look wrong. The plain one is
in tools/plain/, written as directly as possible, with NumPy and without any rounding of our own. A layer adds something to what it
gets: "off" is how far we are from the plain result, compared with the size of what was added. Rounding to 8 bits alone makes about 0.01.
"""

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from max import functional as F
from max._core.driver import Usage
from max.driver import CPU, Buffer
from max.dtype import DType

from models import model_class
from models.shared.borrowed import Whole
from models.shared.gguf import TYPES, UNPACK
from models.shared.layers import BF, F32
from models.shared.modules import expert_shapes

ROOT = Path(__file__).resolve().parents[1]


def state_width():
    """STATE_WIDTH of kernels/state.mojo."""
    known = {}
    for name, value in re.findall(
        r"^comptime (\w+) = ([^#\n]+)", (ROOT / "kernels/state.mojo").read_text(), re.M
    ):
        known[name] = eval(value, {}, known)
    return known["STATE_WIDTH"]


STATE = state_width()
PIECES = 200, 40, 1, 1, 1  # tokens read at once
LIMIT = 0.05
SLOTS = 16


def watched(layer, seen):
    """The same layer, but it notes what it returns."""
    kind = type(layer)

    def forward(self, *a, **k):
        y = kind.forward(self, *a, **k)
        seen.append(y)
        return y

    layer.__class__ = type(kind.__name__, (kind,), {"forward": forward})


class Watching(Whole):
    """Returns every layer's output too."""

    def forward(self, *inputs):
        self.seen().clear()
        out = super().forward(*inputs)
        return *out, *(F.cast(y, F32) for y in self.seen())


def compile_watching(e):
    """The model as an engine model whose outputs are the logits, the token and all layers' outputs."""
    build = e.build

    def with_eyes():
        whole, seen = build(), []
        for layer in whole.model.layers:
            watched(layer, seen)
        whole.__class__ = Watching
        whole.seen = lambda: seen
        return whole

    e.build = with_eyes
    e.compile(e.weights())


def words(f, ids, scale):
    """The words' rows of the table."""
    raw, kind = f.raw("token_embd.weight")
    return UNPACK[kind](np.array(raw[ids])) * np.float32(scale)


def standing_inputs(e, length):
    """Memories, the cache's state and the experts, as the engine makes them."""
    c, put = e.c, lambda a: Buffer.from_numpy(a).to(e.dev)
    out = []
    for l in range(len(c.fixed)):
        if c.fixed[l]:
            out.append(put(np.zeros(c.fixed_size[l], np.float32)))
        else:
            shape = [2, e.max_len if c.near[l] else length, c.kv_heads[l], c.head_dim[l]]
            out.append(put(np.zeros(shape, np.uint16)).view(BF))
    out += [put(np.zeros((c.layers, STATE), np.int32)), put(np.ones((1, 1), np.float32))]
    first = Buffer(DType.uint8, [1 << 20], device=e.dev, usage=Usage.STAGING)  # keeps MAX's pinned pool small
    for l in range(c.without, c.layers):
        out += [Buffer(DType.uint8, [e.few, *s], device=e.dev) for s in expert_shapes(c)]
        for names, shape in zip(e.expert_files(l), expert_shapes(c)):
            b = Buffer(DType.uint8, [c.experts, *shape], device=e.dev, usage=Usage.STAGING)
            there, raws = b.to_numpy(), [e.file.raw(n)[0] for n in names]
            for i in range(c.experts):
                rows = np.concatenate([r.reshape(c.experts, -1, r.shape[-1])[i] for r in raws])
                there[i] = e.pack(np.ascontiguousarray(rows)).reshape(shape)
            out.append(b)
    return first, out


def plain_model(name):
    """tools/plain/NAME.py"""
    spec = importlib.util.spec_from_file_location(name + "_plain", ROOT / f"tools/plain/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(name, layers=8):
    path = subprocess.run(
        [ROOT / "data/cargo/release/llm-cli", "model-find", name],
        check=True,
        capture_output=True,
        text=True,
    )
    path = path.stdout.strip()
    e = model_class(path)()
    plain = plain_model(type(e).__module__.split(".")[-1])
    e.open(path, int(layers))
    p = plain.Plain(e.file, e.c)
    assert all(e.file.at[n][1] in TYPES for n in e.file.at if not n.startswith("blk."))
    e.few = min(SLOTS, e.c.experts)
    compile_watching(e)
    ids = np.random.default_rng(0).integers(1000, e.c.vocab // 2, sum(PIECES))
    first, rest = standing_inputs(e, 512)
    x = p.inputs(ids) if hasattr(p, "inputs") else words(e.file, ids, type(e).words_scale)
    parts, start = [], 0
    for n in PIECES:
        new = [x[start : start + n], np.array([0, n], np.uint32), np.array([start], np.int64)]
        gpu_in = [Buffer.from_numpy(np.ascontiguousarray(a)).to(e.dev) for a in new]
        gpu_in.append(Buffer.from_numpy(np.array([1], np.int64)))
        out = e.model.execute(*gpu_in, *rest)
        parts.append([np.array(o.to(CPU()).to_numpy()) for o in out[2:]])
        start += n
    ours = [np.concatenate(p) for p in zip(*parts)]
    x, wrong = p.first(x) if hasattr(p, "first") else x, 0
    ends = np.cumsum(PIECES)
    print("layer   off, by tokens read at once:", *PIECES)
    for l, y in enumerate(ours):
        right = p.layer(l, x)
        off = np.linalg.norm(y - right, axis=-1) / np.linalg.norm(right - x, axis=-1)
        by_piece = [float(np.median(q)) for q in np.split(off, ends[:-1])]
        bad = not max(by_piece) < LIMIT
        wrong += bad
        print(
            "FAIL" if bad else "OK  ", f"{l:2}", *(f"{o:.4f}" for o in by_piece), "", p.about(l), flush=True
        )
        x = y
    print(json.dumps({"layers": len(ours), "wrong": wrong}))
    sys.exit(bool(wrong))


main(*sys.argv[1:])
