"""Where does one token's time go when every expert is in VRAM in 8 bits? Adds the model's parts one at a time.

Random weights, no disk. The variants run in turn, so a busy PC slows all of them alike. Usage: breakdown.py MODEL [rounds] [variant,...] [experts]
With fewer experts per layer the real work stays the same (8 are used), but fewer GPU blocks start only to find nothing to do.
"""

import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np
from max.driver import Buffer
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops
from max.nn._graph_ops import moe_create_indices, moe_finalize

from engine.bf16 import to_bf16
from engine.cache import WIDTH, new_state, pinned
from engine.engine import Runtime, to_host
from engine.layers import BF, F32, GPU, I8, KERNELS, attend, linear, moe_while_copying, rms_norm, scale_shapes
from engine.models.olmoe import Config, attention, layer_shapes, new_kv, route

LEN = 512
ORDER = {
    "head": "the last step: choosing the word",
    "projections": "attention: its four products",
    "attention": "attention: the rest",
    "route": "choosing the experts",
    "sort": "sorting tokens by expert and back",
    "full": "looking up the slots, and the experts themselves",
}
r = Runtime()
c = Config(sys.argv[1])
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 25
names = sys.argv[3].split(",") if len(sys.argv) > 3 else list(ORDER)
c.experts = int(sys.argv[4]) if len(sys.argv) > 4 else c.experts
MATRICES = [c.experts, 2 * c.ffn, c.dim], [c.experts, c.dim, c.ffn]


def expert_part(level, y, w, l, state, pools, hosts, scales):
    """What the layer adds after the attention, up to the part `level`."""
    weight, index = route(y, w["mlp.gate"], c)
    if level == "full":
        return moe_while_copying(y, weight, index, l, state, pools, hosts, scales, c)
    if level == "sort":
        order, _, restore, *_ = moe_create_indices(ops.reshape(index, [-1]), c.experts)
        return moe_finalize(ops.gather(y, (order // c.k).cast(DType.int32), axis=0), restore, weight, BF)
    return ops.sum(weight, axis=-1).cast(BF) * y


def graph(level):
    """The model with its parts up to `level`, in the order of ORDER."""
    shapes = layer_shapes(c)
    per_layer = [
        BufferType(BF, [2, LEN, c.heads, c.head_dim], GPU),
        *(BufferType(I8, s, GPU) for s in MATRICES),
        *(TensorType(I8, s, DeviceRef.CPU()) for s in MATRICES),
        *(TensorType(F32, s, GPU) for s in scale_shapes(c, 8)),
        *(TensorType(BF, s, GPU) for s in shapes.values()),
    ]
    head = [
        TensorType(BF, ["tokens", c.dim], GPU),
        TensorType(DType.int64, [], DeviceRef.CPU()),
        BufferType(DType.int32, [c.layers, WIDTH], GPU),
        TensorType(BF, [c.dim], GPU),
        TensorType(BF, [c.vocab, c.dim], GPU),
    ]
    with Graph("breakdown_" + level, custom_extensions=KERNELS, input_types=head + per_layer * c.layers) as g:
        x, start, state, norm, lm = g.inputs[: len(head)]
        x, start, n = x.tensor, start.tensor, x.tensor.shape[0]
        count = ops.range(0, ops.shape_to_tensor([n])[0], 1, out_dim=n, dtype=DType.int64, device=GPU)
        pos = count + start.to(GPU)
        for l in range(0 if level == "head" else c.layers):
            at = len(head) + l * len(per_layer)
            kv, pool_a, pool_b, host_a, host_b, scale_a, scale_b, *rest = g.inputs[at : at + len(per_layer)]
            w = {k: t.tensor for k, t in zip(shapes, rest)}
            y = rms_norm(x, w["input_layernorm"], c.eps)
            if level == "projections":
                q, k, v = (linear(y, w[f"self_attn.{m}_proj"]) for m in "qkv")
                x = x + linear(q + k + v, w["self_attn.o_proj"])
                continue
            x = x + attention(y, w, kv.buffer, start, pos, LEN, c, attend)
            if level != "attention":
                y = rms_norm(x, w["post_attention_layernorm"], c.eps)
                pools, hosts = [pool_a.buffer, pool_b.buffer], [host_a.tensor, host_b.tensor]
                scales = [scale_a.tensor, scale_b.tensor]
                x = x + expert_part(level, y, w, l, state.buffer, pools, hosts, scales)
        logits = linear(rms_norm(x, norm.tensor, c.eps), lm.tensor).cast(F32)
        g.output(ops.argmax(logits[-1, :], axis=-1))
    return g


rng = np.random.default_rng(0)
noise = {BF: to_bf16(rng.normal(0, 0.02, 1 << 24)), I8: rng.integers(-127, 128, 1 << 26, np.int8)}


def some(shape, dtype=BF):
    """Random weights: a different piece of the same noise each time, which is quick."""
    a = np.resize(noise[dtype][int(rng.integers(0, 1 << 20)) :], int(np.prod(shape))).reshape(shape)
    return r.put_bf16(a) if dtype == BF else r.put(a)


state = r.put(new_state(c.layers, full=c.experts))
tail = [some([c.dim]), some([c.vocab, c.dim])]
hosts = [pinned(r.dev, I8, s) for s in MATRICES]  # never read: nothing is missing
scales = [r.put(np.full(s, 0.00027, np.float32)) for s in scale_shapes(c, 8)]
inputs = [state, *tail]
for _ in range(c.layers):
    small = [some(s) for s in layer_shapes(c).values()]
    inputs += [new_kv(r, c, LEN), *(some(s, I8) for s in MATRICES), *hosts, *scales, *small]
xs = [some([1, c.dim]) for _ in range(16)]
r.dev.synchronize()
models = {}
for v in names:
    t = time.time()
    models[v] = r.load(graph(v))
    print(f"{v} built in {time.time() - t:.0f}s", flush=True)


def turn(model):
    """(milliseconds a token, of these the CPU busy sending), the medians of 20 tokens."""
    ms = []
    for i in range(24):
        t = time.perf_counter()
        out = model.execute(xs[i % 16], Buffer.from_numpy(np.array(i + 60, np.int64)), *inputs)
        sent = time.perf_counter()
        to_host(out[0])
        ms.append((time.perf_counter() - t, sent - t))
    return np.median(ms[4:], 0) * 1e3


total, sent = {v: [] for v in names}, {v: [] for v in names}
for _ in range(rounds):
    for v in rng.permutation(names):
        a, b = turn(models[v])
        total[v].append(a)
        sent[v].append(b)
print(
    f"\n{'up to this part':16s}{'total ms':>9s}{'added':>8s}   95% range of the added time    CPU busy sending"
)
before = np.zeros(rounds)
for v in names:
    now = np.array(total[v])
    added = now - before
    before = now
    low, high = np.percentile([np.median(rng.choice(added, rounds)) for _ in range(1000)], (2.5, 97.5))
    print(
        f"{v:16s}{np.median(now):9.2f}{np.median(added):8.2f}   {low:5.2f} to {high:5.2f}   "
        f"{np.median(sent[v]):6.2f}   {ORDER[v]}"
    )
