"""Gemma 4's layers written by hand as one MAX graph, without MAX's model library. The engine used this until 2026-12-25.

It gives the same answers at the same speed as engine.models.gemma4, and unlike there each part can be taken out (benchmarks/gemma4_breakdown.py)
and each layer's output be seen (`trace`). research/max_model/compare.py compares the two.
"""

import numpy as np
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

from engine.borrowed import kv_shape
from engine.cache import WIDTH
from engine.layers import BF, F32, GELU, GPU, KERNELS, U8, linear_4, moe_while_copying, positions, rms_norm
from engine.models.gemma4 import Gemma4, attention_core, layer_matrices
from engine.modules import expert_shapes, packed

# A layer's small weights: our name -> the file's
NORMS = {
    "attn_norm": "attn_norm.weight",
    "attn_post": "post_attention_norm.weight",
    "ffn_norm": "ffn_norm.weight",
    "ffn_post": "post_ffw_norm_1.weight",
    "moe_norm": "pre_ffw_norm_2.weight",
    "moe_post": "post_ffw_norm_2.weight",
    "both_post": "post_ffw_norm.weight",
    "route_scale": "ffn_gate_inp.scale",
}
SMALL = NORMS | {
    "q_norm": "attn_q_norm.weight",
    "k_norm": "attn_k_norm.weight",
    "gate": "ffn_gate_inp.weight",
    "expert_scale": "ffn_down_exps.scale",
    "out_scale": "layer_output_scale.weight",
}


def layer_types(c, l):
    """Layer l's weights except the experts, in graph input order: name -> (dtype, shape)."""
    q, kv = c.heads * c.head_dim[l], c.kv_heads[l] * c.head_dim[l]
    return {n: (F32, [c.dim]) for n in NORMS} | {
        "q_norm": (F32, [c.head_dim[l]]),
        "k_norm": (F32, [c.head_dim[l]]),
        "gate": (F32, [c.experts, c.dim]),
        "expert_scale": (F32, [c.experts]),
        "out_scale": (F32, [1]),
        "qkv": (U8, packed(q + (2 if c.near[l] else 1) * kv, c.dim)),
        "o": (U8, packed(c.dim, q)),
        "gate_up": (U8, packed(2 * c.dense, c.dim)),
        "down": (U8, packed(c.dim, c.dense)),
    }


def attention(x, w, kv, start, pos, c, l):
    qkv = linear_4(x, w["qkv"])
    out = attention_core(qkv, w["q_norm"], w["k_norm"], kv, start, pos, c, l)
    return linear_4(out, w["o"])


def route(x, w, c):
    """The experts each token uses, and how much of each."""
    x = rms_norm(x, w["route_scale"], c.eps) * c.dim**-0.5
    weight, index = ops.top_k(ops.softmax(x @ ops.transpose(w["gate"], 0, 1)), c.k)
    index = index.cast(DType.int32)
    return weight / ops.sum(weight, axis=-1) * ops.gather(w["expert_scale"], index, axis=0), index


def dense(x, w, c):
    """The ordinary part beside the experts."""
    a = linear_4(x, w["gate_up"]).cast(F32)
    gate = ops.gelu(a[:, : c.dense], approximate="tanh")
    return linear_4((gate * a[:, c.dense :]).cast(BF), w["down"])


def layer(x, w, kv, start, pos, l, state, pools, hosts, one, c):
    """`x` is float32 between the layers; each product takes bfloat16."""
    norm = lambda t, name: rms_norm(t.cast(F32), w[name], c.eps)
    x = x + norm(attention(norm(x, "attn_norm").cast(BF), w, kv, start, pos, c, l), "attn_post")
    a = dense(norm(x, "ffn_norm").cast(BF), w, c)
    weight, index = route(x, w, c)
    b = norm(x, "moe_norm").cast(BF)
    b = moe_while_copying(b, weight, index, l, state, pools, hosts, [one] * 2, c, act=GELU)
    return (x + norm(norm(a, "ffn_post") + norm(b, "moe_post"), "both_post")) * w["out_scale"]


def model_graph(c, slots, max_len, trace=False):
    """`trace` also returns what every layer hands on, for finding errors."""
    types = [layer_types(c, l) for l in range(c.layers)]
    per_layer = [
        [
            BufferType(BF, kv_shape(c, l, max_len), GPU),
            *(BufferType(U8, [slots, *s], GPU) for s in expert_shapes(c)),
            *(TensorType(U8, [c.experts, *s], DeviceRef.CPU()) for s in expert_shapes(c)),
            *(TensorType(t, s, GPU) for t, s in types[l].values()),
        ]
        for l in range(c.layers)
    ]
    head = [
        TensorType(F32, ["tokens", c.dim], GPU),
        TensorType(DType.int64, [1], GPU),
        BufferType(DType.int32, [c.layers, WIDTH], GPU),
        TensorType(F32, [1, 1], GPU),
        TensorType(F32, [c.dim], GPU),
        TensorType(U8, packed(c.vocab, c.dim), GPU),
    ]
    with Graph("gemma4", input_types=head + sum(per_layer, []), custom_extensions=KERNELS) as g:
        x, start, state, one, norm, words = g.inputs[: len(head)]
        x, seen, at = x.tensor, [], len(head)
        pos, start = positions(start.tensor, x.shape[0])
        for l in range(c.layers):
            kv, pool_a, pool_b, host_a, host_b, *others = g.inputs[at : at + len(per_layer[l])]
            at += len(per_layer[l])
            w = {k: v.tensor for k, v in zip(types[l], others)}
            pools, hosts = [pool_a.buffer, pool_b.buffer], [host_a.tensor, host_b.tensor]
            x = layer(x, w, kv.buffer, start, pos, l, state.buffer, pools, hosts, one.tensor, c)
            seen.append(x)
        last = rms_norm(x[-1:, :], norm.tensor, c.eps).cast(BF)
        logits = ops.tanh(linear_4(last, words.tensor).cast(F32) / c.cap) * c.cap
        g.output(logits, ops.argmax(logits[-1, :], axis=-1), *([ops.stack(seen)] if trace else []))
    return g


class ByHand(Gemma4):
    def compile(self):
        self.words_scale = self.c.dim**0.5
        self.model = self.load(model_graph(self.c, self.slots, self.max_len))

    def load_weights(self, hosts):
        f = self.file
        norm, words = self.put(f.floats("output_norm.weight")), self.put(self.matrix("token_embd.weight"))
        self.inputs, self.pools = [self.state, self.put(np.ones((1, 1), np.float32)), norm, words], []
        for l in range(self.c.layers):
            pool, host = self.experts(l, hosts)
            small = (self.put(f.floats(f"blk.{l}.{n}")) for n in SMALL.values())
            large = (self.put(self.matrix(*names)) for names in layer_matrices(self.c, l).values())
            self.inputs += [self.new_kv(l), *pool, *host, *small, *large]

    def new_inputs(self, ids, start):
        rows, _, position = super().new_inputs(ids, start)
        return rows, position
