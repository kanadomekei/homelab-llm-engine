"""What do 8 bits for the attention and the last product save? Runs both forms of the whole engine in one process, in turn.

The experts are shared, so both fit in VRAM (about 8.5 GB), and a busy PC slows both alike. Usage: rest_bits.py MODEL REF [pairs]
"""

import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np

from engine.engine import to_host
from engine.models.olmoe import Olmoe, model_graph, new_kv, rest_types

STEPS = 40


def say(*a):
    print(*a, flush=True)


e = Olmoe(sys.argv[1], log=say)
c = e.c
per_layer = 7 + len(
    rest_types(c, 8)
)  # the memory of the conversation, 2 pools, 2 hosts, 2 scales, the other weights
first = len(e.inputs) - per_layer * c.layers
other = [e.put(to_host(e.state)), *e.inputs[1:3], *e.product(["lm_head.weight"], 16)]
for l in range(c.layers):
    at = first + l * per_layer
    other += [new_kv(e, c, e.max_len), *e.inputs[at + 1 : at + 7], *e.others(l, 16)]
forms = {
    "all 8 bits": (e.model, e.inputs),
    "experts only": (e.load(model_graph(c, e.slots, e.max_len, 8, 16)), other),
}
say("built")


def turn(form, r):
    """Milliseconds a token over one turn. Both forms get the same positions and words."""
    model, inputs = forms[form]
    ms = []
    for i in range(STEPS):
        at = (r * STEPS + i) % len(ids)
        t = time.perf_counter()
        token = e.put(ids[at : at + 1].astype(np.int64))
        to_host(model.execute(token, e.put(np.array([at], np.int64)), *inputs)[1])
        ms.append((time.perf_counter() - t) * 1e3)
    return np.mean(ms[2:])


ids = np.load(Path(sys.argv[2]) / "ids.npy")[:400]
ms = {k: [] for k in forms}
for r in range(int(sys.argv[3]) if len(sys.argv) > 3 else 100):
    for k in list(forms) if r % 2 else list(forms)[::-1]:
        ms[k].append(turn(k, r))
low, high = (np.array(ms[k]) for k in forms)
rng = np.random.default_rng(0)
boot = [np.median(rng.choice(high - low, len(low))) for _ in range(2000)]
for k, v in ms.items():
    say(f"{k:13s} median {np.median(v):.2f} ms a token, quietest tenth {np.percentile(v, 10):.2f}")
least, most = np.percentile(boot, (2.5, 97.5))
say(
    f"saved {np.median(high - low):.2f} ms (95%: {least:.2f} to {most:.2f}), {np.median(low / high):.2f} of the time"
)
