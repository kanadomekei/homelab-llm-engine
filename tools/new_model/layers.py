"""Compares every layer of a model with a plain calculation of the same layer, to find where a new model goes wrong.

Usage: pixi run layers MODEL [LAYERS]        the first 8 layers, without LAYERS

Each layer gets the same input in both calculations, so one that is wrong does not make the ones after it look wrong. The plain one is
in tools/new_model/plain/, written as directly as possible, with NumPy and without any rounding of our own. A layer adds something to what it
gets: "off" is how far we are from the plain result, compared with the size of what was added. Rounding to 8 bits alone makes about 0.01.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")  # the plain calculations use several threads of their own
import numpy as np
from max import functional as F
from max.driver import CPU, Buffer, Usage
from max.dtype import DType

from models import definition_of
from models.agreed import AGREED
from models.gguf.file import GGUF
from models.gguf.forms import UNPACK, pack_expert
from models.graph.operations import F32, KERNELS
from models.graph.sizes import expert_shapes
from models.graph.whole import CHUNK, Whole

ROOT = Path(__file__).resolve().parents[2]


STATE = AGREED["cache_state"]
PIECES = 200, 40, 4, 1, 1  # tokens read at once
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
    """The model with its weights in VRAM. Its outputs are the logits, the token and all layers' outputs."""
    whole, seen = e.whole(), []
    for layer in whole.model.layers:
        watched(layer, seen)
    whole.__class__ = Watching
    whole.seen = lambda: seen
    compiled = e.session.compile(e.traced(whole).graph, custom_extensions=KERNELS)
    return e.session.init(compiled, weights_registry=e.weights())


def words(f, ids, scale):
    """The words' rows of the table."""
    raw, kind = f.raw("token_embd.weight")
    return UNPACK[kind](np.array(raw[ids])) * np.float32(scale)


def standing_inputs(e, length):
    """Memories, the cache's state and the experts, as the engine makes them."""
    c, put = e.c, lambda a: Buffer.from_numpy(a).to(e.device)
    out = []
    for m in c.memories:
        dtype, shape = m.described(c, length, CHUNK)
        out.append(put(np.zeros(shape, np.float32 if dtype == F32 else np.uint16)))
        if dtype != F32:
            out[-1] = out[-1].view(dtype)
    if c.without < c.layers:
        out += [put(np.zeros((c.layers, STATE), np.int32)), put(np.ones((1, 1), np.float32))]
    first = Buffer(
        DType.uint8, [1 << 20], device=e.device, usage=Usage.STAGING
    )  # keeps MAX's pinned pool small
    for l in range(c.without, c.layers):
        out += [Buffer(DType.uint8, [e.few, *s], device=e.device) for s in expert_shapes(c, l)]
        for names, shape in zip(e.expert_files(l), expert_shapes(c, l)):
            b = Buffer(DType.uint8, [c.experts, *shape], device=e.device, usage=Usage.STAGING)
            there, raws = b.to_numpy(), [e.file.raw(n)[0] for n in names]
            for i in range(c.experts):
                rows = np.concatenate([r.reshape(c.experts, -1, r.shape[-1])[i] for r in raws])
                there[i] = pack_expert(np.ascontiguousarray(rows), e.file.kind(names[0])).reshape(shape)
            out.append(b)
    return first, out


def plain_model(name):
    """tools/new_model/plain/NAME.py"""
    spec = importlib.util.spec_from_file_location(name + "_plain", ROOT / f"tools/new_model/plain/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compute(path, layers, out):
    """Every layer's output from the GPU, in a file."""
    e = definition_of(path)(path, layers)
    p = plain_of(path, e.file, e.c)
    e.few = min(SLOTS, e.c.experts)
    model = compile_watching(e)
    ids = np.random.default_rng(0).integers(1000, e.c.vocab // 2, sum(PIECES))
    first, rest = standing_inputs(e, 512)
    x = p.inputs(ids) if hasattr(p, "inputs") else words(e.file, ids, e.c.words_scale)
    parts, start = [], 0
    for n in PIECES:
        new = [x[start : start + n], np.array([0, n], np.uint32), np.array([start], np.int64)]
        gpu_in = [Buffer.from_numpy(np.ascontiguousarray(a)).to(e.device) for a in new]
        gpu_in.append(Buffer.from_numpy(np.array([1], np.int64)))
        made = model.execute(*gpu_in, *rest)
        parts.append([np.array(o.to(CPU()).to_numpy()) for o in made[2:]])
        start += n
    np.savez(out, x=x, ours=np.stack([np.concatenate(p) for p in zip(*parts)]))


def plain_of(path, file, c):
    return plain_model(definition_of(path).__module__.split(".")[-1]).Plain(file, c)


def compare(path, layers, made):
    file = GGUF(path)
    with np.load(made) as saved:
        x, ours = saved["x"], saved["ours"]
    Path(made).unlink()
    p = plain_of(path, file, definition_of(path).Config(file, layers))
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


def main(name, layers=8):
    path = subprocess.run(
        [ROOT / "data/cargo/release/llm-cli", "model-find", name],
        check=True,
        capture_output=True,
        text=True,
    )
    path, made = path.stdout.strip(), ROOT / "data/tests/layers.npz"
    made.parent.mkdir(parents=True, exist_ok=True)
    compute(path, int(layers), made)
    # The experts fill most of the RAM, and MAX does not give it back. So the comparison takes this program's place.
    os.execv(sys.executable, [sys.executable, __file__, "compare", path, str(layers), str(made)])


if sys.argv[1:2] == ["compare"]:
    compare(sys.argv[2], int(sys.argv[3]), sys.argv[4])
else:
    main(*sys.argv[1:])
