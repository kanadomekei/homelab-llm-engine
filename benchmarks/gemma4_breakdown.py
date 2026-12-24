"""Splits the time of one Gemma 4 step (one token, or many of a prompt) into parts, by adding them one at a time. All experts used are in VRAM, so nothing is copied.

The layers are the hand-written ones of support/gemma4_by_hand.py, because parts of MAX's cannot be taken out.
Random weights, shared between the layers: about 2 GB of VRAM and 1 GB of RAM. The variants run in turn, so a busy PC slows all of them alike.
"sent" is how long the CPU needs to hand the work to the GPU; the GPU computes meanwhile.
Usage: MODELS=DIR ./run.sh benchmarks/gemma4_breakdown.py /models/FILE.gguf [rounds] [position] [tokens at once]    (only the sizes are read from the file)
"""

import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np
from max.graph import ops

from engine.borrowed import kv_shape
from engine.cache import new_state, pinned
from engine.engine import Runtime, to_host
from engine.gguf import GGUF
from engine.layers import BF, F32, GELU, U8, moe_while_copying, rms_norm
from engine.models.gemma4 import Config
from engine.modules import expert_shapes, packed
from support import gemma4_by_hand as by_hand
from support.gemma4_by_hand import attention, dense, layer_types, model_graph, route

LEN = 2048
PARTS = ["head", "attention", "dense", "choosing", "experts"]
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 25
at = int(sys.argv[3]) if len(sys.argv) > 3 else 200
n = int(sys.argv[4]) if len(sys.argv) > 4 else 1
c = Config(GGUF(sys.argv[1]))
r = Runtime()
rng = np.random.default_rng(0)


def say(*a):
    print(*a, flush=True)


def random_4_bits(shape, into=None):
    """Random 4-bit weights with small scales."""
    a = np.empty(shape, np.uint8) if into is None else into
    flat = a.reshape(-1, shape[-2] * shape[-1])
    weights = flat.shape[1] // 9 * 8
    flat[:, :weights] = rng.integers(0, 256, weights, np.uint8)
    flat[:, weights:] = np.full((flat.shape[1] - weights) // 2, 0.004, np.float16).view(np.uint8)
    return a


def random_weight(name, dtype, shape):
    if dtype == U8:
        return r.put(random_4_bits(shape))
    if name == "gate":
        return r.put((rng.standard_normal(shape) * 0.02).astype(np.float32))
    return r.put(np.ones(shape, np.float32))


def random_inputs():
    """The graph's inputs after x and the position. All layers of a kind share one set."""
    hosts = [pinned(r.dev, U8, [c.experts, *s]) for s in expert_shapes(c)]
    for h in hosts:
        random_4_bits(h.shape, h.to_numpy())
    pools = [h.to(r.dev) for h in hosts]
    kinds = {}
    for l in range(c.layers):
        if c.near[l] not in kinds:
            kv = r.put_bf16(np.zeros(kv_shape(c, l, LEN), np.uint16))
            small = [random_weight(k, *v) for k, v in layer_types(c, l).items()]
            kinds[c.near[l]] = [kv, *pools, *hosts, *small]
    head = [
        r.put(new_state(c.layers, full=c.experts)),
        r.put(np.ones((1, 1), np.float32)),
        r.put(np.ones(c.dim, np.float32)),
        r.put(random_4_bits(packed(c.vocab, c.dim))),
    ]
    return head + sum((kinds[c.near[l]] for l in range(c.layers)), [])


def variant(parts):
    """The model with only the first `parts` of PARTS. Follows support.gemma4_by_hand.layer."""

    def layer(x, w, kv, start, pos, l, state, pools, hosts, one, c):
        norm = lambda t, name: rms_norm(t.cast(F32), w[name], c.eps)
        if parts > 1:
            x = x + norm(attention(norm(x, "attn_norm").cast(BF), w, kv, start, pos, c, l), "attn_post")
        if parts < 3:
            return x
        y = norm(dense(norm(x, "ffn_norm").cast(BF), w, c), "ffn_post")
        if parts > 3:
            weight, index = route(x, w, c)
        if parts == 4:
            y = y + ops.sum(weight * index.cast(F32), axis=-1)
        if parts == 5:
            a = norm(x, "moe_norm").cast(BF)
            a = moe_while_copying(a, weight, index, l, state, pools, hosts, [one] * 2, c, act=GELU)
            y = y + norm(a, "moe_post")
        return (x + norm(y, "both_post")) * w["out_scale"]

    whole, by_hand.layer = by_hand.layer, layer
    try:
        return r.load(model_graph(c, c.experts, LEN))
    finally:
        by_hand.layer = whole


def turn(model):
    """(milliseconds a step, of these the CPU busy sending), the medians of a few steps."""
    ms = []
    for _ in range(12 if n == 1 else 3):
        t = time.perf_counter()
        out = model.execute(x, start, *inputs)
        sent = time.perf_counter()
        to_host(out[1])
        ms.append((time.perf_counter() - t, sent - t))
    return np.median(ms[3 if n == 1 else 1 :], 0) * 1e3


inputs = random_inputs()
x = r.put(rng.standard_normal((n, c.dim)).astype(np.float32))
start = r.put(np.array([at], np.int64))
t = time.time()
models = [variant(i + 1) for i in range(len(PARTS))]
say(f"built in {time.time() - t:.0f}s")
total, sent = np.zeros((2, rounds, len(PARTS)))
for k in range(-1, rounds):
    for i in rng.permutation(len(PARTS)):
        ms = turn(models[i])
        if k >= 0:  # the first round is a warm-up
            total[k, i], sent[k, i] = ms
for i, part in enumerate(PARTS):
    added = total[:, i] - (total[:, i - 1] if i else 0)
    low, high = np.percentile(added, (5, 95))
    say(
        f"{part:10s} {np.median(added):5.2f} ms ({low:5.2f} to {high:5.2f})   "
        f"up to here {np.median(total[:, i]):5.2f}, sent in {np.median(sent[:, i]):5.2f}"
    )
