"""OLMoE: its sizes, its layers as a MAX graph, and the engine that runs it.

With 8-bit weights (the default) all 64 experts of a layer fit in VRAM, so they are loaded at the start and nothing is copied later.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from max.driver import Buffer
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops
from max.nn._graph_ops import grouped_matmul_ragged, moe_create_indices, moe_finalize

from engine.cache import WIDTH, new_state, pinned
from engine.engine import Engine, timed
from engine.layers import (
    BF,
    F16,
    F32,
    GPU,
    I8,
    KERNELS,
    WEIGHT,
    attend,
    linear,
    linear_8,
    moe_while_copying,
    positions,
    rms_norm,
    rope,
    rope_frequencies,
    scale_shapes,
    store,
)
from engine.weights import Weights, to_8_bits, to_8_bits_fine


class Config:
    def __init__(self, model):
        c = json.loads((Path(model) / "config.json").read_text())
        assert c["num_key_value_heads"] == c["num_attention_heads"] and c["clip_qkv"] is None
        assert not c["norm_topk_prob"] and not c["attention_bias"] and not c["tie_word_embeddings"]
        assert c["rope_scaling"] is None
        self.layers = c["num_hidden_layers"]
        self.dim = c["hidden_size"]
        self.heads = c["num_attention_heads"]
        self.head_dim = self.dim // self.heads
        self.experts = c["num_experts"]
        self.k = c["num_experts_per_tok"]
        self.ffn = c["intermediate_size"]
        self.vocab = c["vocab_size"]
        self.eps = c.get("rms_norm_eps", 1e-5)  # the transformers default; this config leaves it out
        self.freq = rope_frequencies(c["rope_theta"], self.head_dim)


def layer_shapes(c):
    """The layer's weights except the experts, in graph input order."""
    d = [c.dim]
    return {
        "input_layernorm": d,
        "self_attn.q_proj": d * 2,
        "self_attn.k_proj": d * 2,
        "self_attn.v_proj": d * 2,
        "self_attn.o_proj": d * 2,
        "self_attn.q_norm": d,
        "self_attn.k_norm": d,
        "post_attention_layernorm": d,
        "mlp.gate": [c.experts, c.dim],
    }


def rest_types(c, rest):
    """The same with their types, for `rest` bits: name -> (dtype, shape). With 8 bits q, k and v are one matrix."""
    if rest == 16:
        return {k: (BF, s) for k, s in layer_shapes(c).items()}
    d = c.dim
    kept = {k: (BF, s) for k, s in layer_shapes(c).items() if not k.endswith("proj")}
    qkv = {"qkv": (I8, [3 * d, d]), "qkv scale": (F16, [3 * d, d // 32])}
    return kept | qkv | {"o": (I8, [d, d]), "o scale": (F16, [d, d // 32])}


def split_heads(t, c):
    return ops.reshape(t, [t.shape[0], c.heads, c.head_dim])


def attention(x, w, kv, start, pos, max_len, c, attend=None):
    """`attend(q, kv, start)`, if given, replaces the standard ops between the memory and the last product."""
    n = x.shape[0]
    q = split_heads(rms_norm(linear(x, w["self_attn.q_proj"]), w["self_attn.q_norm"], c.eps), c)
    q = rope(q, pos, c.freq)
    k = split_heads(rms_norm(linear(x, w["self_attn.k_proj"]), w["self_attn.k_norm"], c.eps), c)
    k = rope(k, pos, c.freq)
    v = split_heads(linear(x, w["self_attn.v_proj"]), c)
    if attend:
        store(kv, k, v, start)
        out = attend(q, kv, start)
    else:
        out = standard_attend(q, k, v, kv, start, pos, max_len, c)
    return linear(ops.reshape(out, [n, c.dim]), w["self_attn.o_proj"])


def standard_attend(q, k, v, kv, start, pos, max_len, c):
    """The same with MAX's own operations: they read the whole memory and hide the positions not in use."""
    n = q.shape[0]
    new = slice(start, start + ops.shape_to_tensor([n])[0])
    ops.buffer_store_slice(kv, ops.stack([k, v]), [slice(None), (new, n)])
    all_kv = ops.buffer_load(kv)
    q, k, v = (ops.transpose(t, 0, 1) for t in (q, all_kv[0], all_kv[1]))  # [heads, tokens, head_dim]
    score = (q @ ops.transpose(k, 1, 2)).cast(F32) * (c.head_dim**-0.5)
    seen = ops.range(0, max_len, 1, out_dim=max_len, dtype=DType.int64, device=GPU)
    visible = ops.unsqueeze(ops.unsqueeze(seen, 0) <= ops.unsqueeze(pos, 1), 0)
    score = ops.where(visible, score, ops.constant(-1e30, F32, device=GPU))
    return ops.transpose(ops.softmax(score).cast(BF) @ v, 0, 1)


def attention_8(x, w, kv, start, pos, c):
    """`attention` with 8-bit weights. One product makes q, k and v."""
    n, d = x.shape[0], c.dim
    qkv = linear_8(x, w["qkv"], w["qkv scale"])
    q, k = qkv[:, :d], qkv[:, d : 2 * d]
    q = rope(split_heads(rms_norm(q, w["self_attn.q_norm"], c.eps), c), pos, c.freq)
    k = rope(split_heads(rms_norm(k, w["self_attn.k_norm"], c.eps), c), pos, c.freq)
    store(kv, k, split_heads(qkv[:, 2 * d :], c), start)
    return linear_8(ops.reshape(attend(q, kv, start), [n, d]), w["o"], w["o scale"])


def route(x, gate, c):
    prob = ops.softmax(linear(x, gate).cast(F32))
    weight, index = ops.top_k(prob, c.k)
    return weight, index.cast(DType.int32)


def moe(x, weight, index, gate_up, down, c, matmul=grouped_matmul_ragged):
    """`index` picks rows of gate_up and down: expert numbers here, cache slots in the engine."""
    order, starts, restore, ids, stats = moe_create_indices(ops.reshape(index, [-1]), int(gate_up.shape[0]))
    y = ops.gather(x, (order // c.k).cast(DType.int32), axis=0)
    y = matmul(y, gate_up, starts, ids, stats)
    y = ops.silu(y[:, : c.ffn]) * y[:, c.ffn :]
    y = matmul(y, down, starts, ids, stats)
    return moe_finalize(y, restore, weight, BF)


def model_graph(c, slots, max_len, bits, rest):
    small = rest_types(c, rest)
    matrices = [2 * c.ffn, c.dim], [c.dim, c.ffn]
    per_layer = [
        BufferType(BF, [2, max_len, c.heads, c.head_dim], GPU),
        *(BufferType(WEIGHT[bits], [slots, *s], GPU) for s in matrices),
        *(TensorType(WEIGHT[bits], [c.experts, *s], DeviceRef.CPU()) for s in matrices),
        *(TensorType(F32, s, GPU) for s in scale_shapes(c, bits)),
        *(TensorType(t, s, GPU) for t, s in small.values()),
    ]
    head = [
        TensorType(DType.int64, ["tokens"], GPU),
        TensorType(DType.int64, [1], GPU),
        BufferType(DType.int32, [c.layers, WIDTH], GPU),
        TensorType(BF, [c.vocab, c.dim], GPU),
        TensorType(BF, [c.dim], GPU),
        TensorType(WEIGHT[rest], [c.vocab, c.dim], GPU),
        TensorType(F16, [c.vocab, c.dim // 32], GPU),
    ]
    with Graph("olmoe_cached", input_types=head + per_layer * c.layers, custom_extensions=KERNELS) as g:
        ids, start, state, embed, norm, lm, lm_scale = g.inputs[: len(head)]
        pos, start = positions(start.tensor, ids.tensor.shape[0])
        x = ops.gather(embed.tensor, ids.tensor, axis=0)
        for l in range(c.layers):
            at = len(head) + l * len(per_layer)
            kv, pool_a, pool_b, host_a, host_b, scale_a, scale_b, *others = g.inputs[at : at + len(per_layer)]
            w = {k: v.tensor for k, v in zip(small, others)}
            y = rms_norm(x, w["input_layernorm"], c.eps)
            if rest == 8:
                x = x + attention_8(y, w, kv.buffer, start, pos, c)
            else:
                x = x + attention(y, w, kv.buffer, start, pos, max_len, c, attend)
            y = rms_norm(x, w["post_attention_layernorm"], c.eps)
            weight, index = route(y, w["mlp.gate"], c)
            pools, hosts = [pool_a.buffer, pool_b.buffer], [host_a.tensor, host_b.tensor]
            scales = [scale_a.tensor, scale_b.tensor]
            x = x + moe_while_copying(y, weight, index, l, state.buffer, pools, hosts, scales, c)
        x = rms_norm(x, norm.tensor, c.eps)
        logits = (linear_8(x, lm.tensor, lm_scale.tensor) if rest == 8 else linear(x, lm.tensor)).cast(F32)
        g.output(logits, ops.argmax(logits[-1, :], axis=-1))
    return g


def new_kv(runtime, c, max_len):
    """Must start at zero: attention gives unused rows weight 0, but 0 * NaN from stale memory is still NaN."""
    return runtime.put_bf16(np.zeros((2, max_len, c.heads, c.head_dim), np.uint16))


class Olmoe(Engine):
    def __init__(self, model, slots=None, max_len=512, log=print, layers=None, bits=8, rest=None):
        """`bits` is for the experts, `rest` for the attention and the last product (the same unless given)."""
        c = Config(model)
        c.layers = layers or c.layers
        super().__init__(
            c, slots or (c.experts if bits == 8 else 37), max_len, chunk=64
        )  # every token's logits come back, so not many at once
        self.w = Weights(model)
        self.bits, rest = bits, rest or bits
        with timed(log, "compiled"):
            self.model = self.load(model_graph(c, self.slots, max_len, bits, rest))
        with timed(log, "weights loaded"):
            self.load_weights(rest)
            self.dev.synchronize()

    def load_weights(self, rest):
        c, full = self.c, self.slots == self.c.experts
        self.state = self.put(new_state(c.layers, full=c.experts if full else 0))
        self.inputs = [
            self.state,
            self.put_bf16(self.w["model.embed_tokens.weight"]),
            self.put_bf16(self.w["model.norm.weight"]),
            *self.product(["lm_head.weight"], rest),
        ]
        self.pools = []
        for l in range(c.layers):
            hosts, scales = self.experts(l)
            if full:
                pool = [h.to(self.dev) for h in hosts]
            else:
                pool = [Buffer(h.dtype, [self.slots, *h.shape[1:]], device=self.dev) for h in hosts]
            self.pools.append((pool, hosts))
            kv = new_kv(self, c, self.max_len)
            self.inputs += [kv, *pool, *hosts, *map(self.put, scales), *self.others(l, rest)]

    def product(self, names, rest):
        """The named matrices, one above the other, and their scales (in 16 bits nothing reads them)."""
        w = np.concatenate([self.w[n] for n in names])
        if rest == 16:
            return self.put_bf16(w), self.put(np.ones((len(w), w.shape[1] // 32), np.float16))
        return [self.put(a) for a in to_8_bits_fine(w)]

    def others(self, l, rest):
        """Layer l's weights except the experts, in the order of `rest_types`."""
        name = lambda n: f"model.layers.{l}.{n}.weight"
        if rest == 16:
            return [self.put_bf16(self.w[name(n)]) for n in layer_shapes(self.c)]
        kept = [n for n in rest_types(self.c, 8) if n in layer_shapes(self.c)]
        return [
            *(self.put_bf16(self.w[name(n)]) for n in kept),
            *self.product([name(f"self_attn.{m}_proj") for m in "qkv"], 8),
            *self.product([name("self_attn.o_proj")], 8),
        ]

    def experts(self, l):
        """Layer l's two expert matrices in pinned RAM, and their scales."""
        c = self.c
        shapes = [c.experts, 2 * c.ffn, c.dim], [c.experts, c.dim, c.ffn]
        scales = [np.ones(s, np.float32) for s in scale_shapes(c, self.bits)]
        if self.bits == 16:
            hosts = [pinned(self.dev, DType.uint16, s) for s in shapes]
            self.w.experts(l, c, [h.to_numpy() for h in hosts])
            return [h.view(BF) for h in hosts], scales
        hosts = [pinned(self.dev, I8, s) for s in shapes]
        gate_up, down = (h.to_numpy() for h in hosts)
        gate_up_scale, down_scale = scales
        jobs = []
        with ThreadPoolExecutor(3) as work:  # this thread reads the file in order while three others round
            for e in sorted(range(c.experts), key=str):
                gate, up = slice(None, c.ffn), slice(c.ffn, None)
                for name, whole, scale in (
                    ("down", down[e], down_scale[e]),
                    ("gate", gate_up[e, gate], gate_up_scale[e, gate]),
                    ("up", gate_up[e, up], gate_up_scale[e, up]),
                ):
                    w = np.array(self.w[f"model.layers.{l}.mlp.experts.{e}.{name}_proj.weight"])
                    jobs.append(work.submit(to_8_bits, w, whole, scale))
        for j in jobs:
            j.result()  # raises if one failed
        return hosts, scales
