"""Runs all 16 OLMoE layers in MAX, swapping weights in layer by layer, and compares with make_reference.py's results.

"full" feeds each text at once. "steps" feeds 32 tokens, then one at a time through the KV cache, as in a chat.
Usage: olmoe_standard.py MODEL REF [layers]
"""

import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np
from max.driver import Buffer
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

from engine.engine import Runtime, to_host
from engine.layers import BF, F32, GPU, linear, rms_norm
from engine.models.olmoe import Config, attention, layer_shapes, moe, new_kv, route
from engine.weights import Weights
from support.checks import relative_error

LEN = 512
r, w, c = Runtime(), Weights(sys.argv[1]), Config(sys.argv[1])
layers = int(sys.argv[3]) if len(sys.argv) > 3 else c.layers
ref = lambda n: np.load(Path(sys.argv[2]) / f"{n}.npy", mmap_mode="r")
weight = lambda name: r.put_bf16(w[name])


def layer_graph():
    shapes = layer_shapes(c)
    types = [
        TensorType(BF, ["tokens", c.dim], GPU),
        TensorType(DType.int64, [], DeviceRef.CPU()),
        BufferType(BF, [2, LEN, c.heads, c.head_dim], GPU),
        TensorType(BF, [c.experts, 2 * c.ffn, c.dim], GPU),
        TensorType(BF, [c.experts, c.dim, c.ffn], GPU),
        *(TensorType(BF, s, GPU) for s in shapes.values()),
    ]
    with Graph("olmoe_layer", input_types=types) as g:
        x, start, kv, gate_up, down, *rest = g.inputs
        x, start = x.tensor, start.tensor
        w = {k: v.tensor for k, v in zip(shapes, rest)}
        n = x.shape[0]
        count = ops.range(0, ops.shape_to_tensor([n])[0], 1, out_dim=n, dtype=DType.int64, device=GPU)
        pos = count + start.to(GPU)
        x = x + attention(rms_norm(x, w["input_layernorm"], c.eps), w, kv.buffer, start, pos, LEN, c)
        y = rms_norm(x, w["post_attention_layernorm"], c.eps)
        share, index = route(y, w["mlp.gate"], c)
        g.output(x + moe(y, share, index, gate_up.tensor, down.tensor, c), index)
    return g


def head_graph():
    types = [["tokens", c.dim], [c.dim], [c.vocab, c.dim]]
    with Graph("olmoe_head", input_types=[TensorType(BF, s, GPU) for s in types]) as g:
        x, norm, head = (v.tensor for v in g.inputs)
        g.output(linear(rms_norm(x, norm, c.eps), head).cast(F32))
    return g


def embed_graph():
    types = [TensorType(DType.int64, ["tokens"], GPU), TensorType(BF, [c.vocab, c.dim], GPU)]
    with Graph("olmoe_embed", input_types=types) as g:
        ids, table = (v.tensor for v in g.inputs)
        g.output(ops.gather(table, ids, axis=0))
    return g


def run_layer(x, in_steps, weights):
    """One text through one layer. Returns the output and the chosen experts."""
    kv, n, picks = new_kv(r, c, LEN), x.shape[0], []
    out = Buffer(BF, [n, c.dim], device=r.dev)
    cuts = [0, *range(32, n + 1)] if in_steps else [0, n]
    for a, b in zip(cuts, cuts[1:]):
        y, index = layer.execute(x[a:b, :], Buffer.from_numpy(np.array(a, np.int64)), kv, *weights)
        out[a:b, :].inplace_copy_from(y)
        picks.append(to_host(index))
        del y, index  # a held output pins the call's whole workspace
    return out, np.concatenate(picks)


def shared(a, b):
    """The share of the experts in a that are also in b, token by token."""
    return (a[:, :, None] == b[:, None, :]).any(2).mean()


t0 = time.time()
layer, head, embed = (r.load(g) for g in (layer_graph(), head_graph(), embed_graph()))
print(f"compiled in {time.time() - t0:.0f}s", flush=True)
ends = np.cumsum(ref("lengths"))
texts = [np.array(ref("ids")[a:b], np.int64) for a, b in zip(ends - ref("lengths"), ends)]
table = weight("model.embed_tokens.weight")
h = {mode: [embed.execute(r.put(ids), table)[0] for ids in texts] for mode in ("full", "steps")}
joined = lambda mode: np.concatenate([to_host(x) for x in h[mode]])
assert np.array_equal(joined("full"), ref("f32_h0")), "embeddings differ"

print("       error against float32          experts shared with float32")
print("layer  full   steps  transformers-bf16 | full   steps  transformers-bf16")
for i in range(layers):
    weights = [r.put_bf16(a) for a in w.experts(i, c)] + [
        weight(f"model.layers.{i}.{n}.weight") for n in layer_shapes(c)
    ]
    picks = {}
    for mode in h:
        h[mode], chosen = zip(*(run_layer(x, mode == "steps", weights) for x in h[mode]))
        picks[mode] = np.concatenate(chosen)
    del weights  # free this layer before loading the next
    want, want_picks = ref(f"f32_h{i + 1}"), ref("f32_experts")[:, i]
    errors = [relative_error(x, want) for x in (joined("full"), joined("steps"), ref(f"bf16_h{i + 1}"))]
    shares = [shared(x, want_picks) for x in (picks["full"], picks["steps"], ref("bf16_experts")[:, i])]
    print(
        f"{i:5d}  {' '.join(f'{e:6.2%}' for e in errors)}            | {' '.join(f'{s:6.2%}' for s in shares)}"
        f"   {time.time() - t0:.0f}s",
        flush=True,
    )
if layers < c.layers:
    sys.exit()

want, hf = ref("f32_logits"), ref("bf16_logits")
top = want.argmax(1)
same_top = lambda x: (x.argmax(1) == top).mean()
base = relative_error(hf, want)
print(f"logits: transformers-bf16 error {base:.2%}, same top token {same_top(hf):.2%}")
norm, lm, ok = weight("model.norm.weight"), weight("lm_head.weight"), True
for mode in h:
    got = np.concatenate([to_host(head.execute(x, norm, lm)[0]) for x in h[mode]])
    error = relative_error(got, want)
    good = error < 1.25 * base and same_top(got) > same_top(hf) - 0.01
    ok = ok and good
    print(
        f"logits: MAX {mode:5s}         error {error:.2%}, same top token {same_top(got):.2%}  {'OK' if good else 'FAIL'}"
    )
print(f"{time.time() - t0:.0f}s")
sys.exit(not ok)
