"""Saves the first six layers of gpt-oss as a compiled graph, all it needs as plain files, and what the engine answers with it.

See try.sh. How many experts are in VRAM stays open ("slots"), so one saved graph suits any free VRAM.
"""

import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[2])
import numpy as np
from max.engine import InferenceSession
from max.graph import BufferType

from engine.cache import new_state
from engine.engine import to_host
from engine.models.gpt_oss import GptOss

LAYERS, STEPS, READ = 6, 200, 32
OUT = Path("/out")


class Saved(GptOss):
    def types(self):
        """The same, but with an open number of slots."""
        types = super().types()
        first = 3 + self.c.layers + 2  # before them: rows, offsets, start, memories, state, one
        for i in range(first, len(types), 4):
            for j in (i, i + 1):
                t = types[j]
                types[j] = BufferType(t.dtype, ["slots", *t.shape[1:]], t.device)
        return types


# `compile` of a module does not hand out the compiled graph: catch it on its way
compiled, usual = [], InferenceSession.compile


def compile(self, *a, **k):
    compiled.append(usual(self, *a, **k))
    return compiled[-1]


InferenceSession.compile = compile
e = Saved("/models/gpt-oss-20b-MXFP4.gguf", layers=LAYERS, slots=16, max_len=1024, chunk=64)
compiled[-1].export_mef(OUT / "gpt.mef")

with open(OUT / "weights.bin", "wb") as f, open(OUT / "weights.txt", "w") as names:
    for name, x in e.weights().items():
        f.write(bytes(-f.tell() % 64))
        names.write(f"{name} {f.tell()}\n")
        f.write(np.ascontiguousarray(x).tobytes())
with open(OUT / "experts.bin", "wb") as f:
    for _, hosts in e.pools:
        for h in hosts:
            f.write(h.to_numpy().tobytes())
ids = [int(i) for i in np.random.default_rng(0).integers(1000, 50000, READ + STEPS)]
np.concatenate([e.new_inputs([i], 0)[0] for i in ids]).astype(np.float32).tofile(OUT / "rows.bin")

for _ in range(2):  # the first time is a warm-up
    e.forget()
    e.state.inplace_copy_from(e.put(new_state(LAYERS)))
    out, times = [to_host(e.step(ids[:READ], 0)[0])[-1].copy()], []
    for i, token in enumerate(ids[READ:]):
        t = time.perf_counter()
        logits, likeliest = e.step([token], READ + i)
        to_host(likeliest)
        times.append(time.perf_counter() - t)
        out.append(to_host(logits)[-1].copy())
np.stack(out).tofile(OUT / "python.bin")
print(f"Python, 16 slots: {np.median(times) * 1e3:.2f} ms a token")
