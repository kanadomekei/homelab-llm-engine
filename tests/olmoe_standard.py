"""Runs all 16 OLMoE layers in MAX, swapping weights in layer by layer, and compares with make_reference.py's results.

"full" feeds each text at once. "steps" feeds 32 tokens, then one at a time through the KV cache, as in a chat.
Usage: olmoe_standard.py MODEL REF [layers]
"""
import sys, time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np
from max.driver import CPU, Buffer
from max.dtype import DType
from engine.engine import *


def layer_graph(c, max_len):
    shapes = layer_shapes(c)
    with Graph("olmoe_layer", input_types=[
            TensorType(BF, ["tokens", c.dim], GPU), TensorType(DType.int64, [], DeviceRef.CPU()),
            BufferType(BF, [2, max_len, c.heads, c.head_dim], GPU),
            TensorType(BF, [c.experts, 2 * c.ffn, c.dim], GPU), TensorType(BF, [c.experts, c.dim, c.ffn], GPU),
            *(TensorType(BF, s, GPU) for s in shapes.values())]) as g:
        x, start, kv, gate_up, down, *rest = g.inputs
        x, start, w = x.tensor, start.tensor, {k: v.tensor for k, v in zip(shapes, rest)}
        n = x.shape[0]
        pos = ops.range(0, ops.shape_to_tensor([n])[0], 1, out_dim=n, dtype=DType.int64, device=GPU) + start.to(GPU)
        x = x + attention(rms_norm(x, w["input_layernorm"], c.eps), w, kv.buffer, start, pos, max_len, c)
        y = rms_norm(x, w["post_attention_layernorm"], c.eps)
        weight, index = route(y, w["mlp.gate"], c)
        g.output(x + moe(y, weight, index, gate_up.tensor, down.tensor, c), index)
    return g


def head_graph(c):
    with Graph("olmoe_head", input_types=[TensorType(BF, ["tokens", c.dim], GPU), TensorType(BF, [c.dim], GPU),
                                          TensorType(BF, [c.vocab, c.dim], GPU)]) as g:
        x, norm, head = (v.tensor for v in g.inputs)
        g.output(linear(rms_norm(x, norm, c.eps), head).cast(F32))
    return g


def embed_graph(c):
    with Graph("olmoe_embed", input_types=[TensorType(DType.int64, ["tokens"], GPU), TensorType(BF, [c.vocab, c.dim], GPU)]) as g:
        g.output(ops.gather(g.inputs[1].tensor, g.inputs[0].tensor, axis=0))
    return g


ref = lambda n: np.load(Path(sys.argv[2]) / f"{n}.npy", mmap_mode="r")
t0 = time.time(); m = Runtime(sys.argv[1]); c = m.c; L = int(sys.argv[3]) if len(sys.argv) > 3 else c.layers
layer, head, embed = (m.load(g) for g in (layer_graph(c, 512), head_graph(c), embed_graph(c)))
print(f"compiled in {time.time() - t0:.0f}s", flush=True)
ends = np.cumsum(ref("lengths")); spans = list(zip(ends - ref("lengths"), ends))
host = lambda b: b.to(CPU()).to_numpy()
f32 = lambda b: ((lambda u: u.astype(np.uint32) << 16)(host(b.view(DType.uint16)))).view(np.float32)
err = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
same = lambda a, b: (a[:, :, None] == b[:, None, :]).any(2).mean()

table = m.bf16(m.w["model.embed_tokens.weight"])
h = {k: [embed.execute(Buffer.from_numpy(np.array(ref("ids")[a:b], np.int64)).to(m.dev), table)[0] for a, b in spans] for k in ("full", "steps")}
assert np.array_equal(np.concatenate([f32(x) for x in h["full"]]), ref("f32_h0")), "embeddings differ"
print("       error against float32          experts shared with float32\nlayer  full   steps  transformers-bf16 | full   steps  transformers-bf16")
for i in range(L):
    gate_up, down = map(m.bf16, m.w.experts(i, c)); small = m.small_weights(i); picks = {}
    for mode in h:
        got = []
        for s, x in enumerate(h[mode]):
            kv, n = m.new_kv(512), x.shape[0]; new = Buffer(BF, [n, c.dim], device=m.dev)
            cuts = [0, n] if mode == "full" else [0, *range(32, n + 1)]
            for a, b in zip(cuts, cuts[1:]):
                y, e = layer.execute(x[a:b, :], Buffer.from_numpy(np.array(a, np.int64)), kv, gate_up, down, *small)
                new[a:b, :].inplace_copy_from(y); got.append(host(e)); del y, e   # a held output pins the call's whole workspace
            h[mode][s] = new
        picks[mode] = np.concatenate(got)
    want, hf = ref(f"f32_h{i + 1}"), ref(f"bf16_h{i + 1}"); r = {k: np.concatenate([f32(x) for x in h[k]]) for k in h}
    we, he = ref("f32_experts")[:, i], ref("bf16_experts")[:, i]
    print(f"{i:5d}  {err(r['full'], want):6.2%} {err(r['steps'], want):6.2%} {err(hf, want):6.2%}            | "
          f"{same(picks['full'], we):6.2%} {same(picks['steps'], we):6.2%} {same(he, we):6.2%}   {time.time() - t0:.0f}s", flush=True)
    del gate_up, down, small                                  # free this layer before loading the next
if L < c.layers: sys.exit()
want, hf = ref("f32_logits"), ref("bf16_logits"); top = want.argmax(1); ok = True
norm, lm = m.bf16(m.w["model.norm.weight"]), m.bf16(m.w["lm_head.weight"]); base = err(hf, want), (hf.argmax(1) == top).mean()
print(f"logits: transformers-bf16 error {base[0]:.2%}, same top token {base[1]:.2%}")
for k in h:
    got = np.concatenate([host(head.execute(x, norm, lm)[0]) for x in h[k]]); e, a = err(got, want), (got.argmax(1) == top).mean()
    good = e < 1.25 * base[0] and a > base[1] - 0.01; ok &= bool(good)
    print(f"logits: MAX {k:5s}         error {e:.2%}, same top token {a:.2%}  {'OK' if good else 'FAIL'}")
print(f"{time.time() - t0:.0f}s"); sys.exit(not ok)
