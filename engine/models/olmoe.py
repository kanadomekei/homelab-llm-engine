"""OLMoE as a MAX graph: its sizes, its layers, and the whole model with the expert cache."""
import json
from pathlib import Path

from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops
from max.nn._graph_ops import grouped_matmul_ragged, moe_create_indices, moe_finalize

from engine.cache import WIDTH
from engine.layers import BF, F16, F32, GPU, KERNELS, WEIGHT, attend, linear, linear_8, moe_while_copying, rms_norm, rope, scale_shapes


class Config:
    def __init__(self, model):
        c = json.loads((Path(model) / "config.json").read_text())
        self.dim, self.heads, self.layers = c["hidden_size"], c["num_attention_heads"], c["num_hidden_layers"]
        self.experts, self.k, self.ffn = c["num_experts"], c["num_experts_per_tok"], c["intermediate_size"]
        self.vocab, self.eps, self.theta = c["vocab_size"], c.get("rms_norm_eps", 1e-5), c["rope_theta"]  # 1e-5: the transformers default; this config leaves it out
        self.head_dim = self.dim // self.heads
        assert c["num_key_value_heads"] == self.heads and not c["norm_topk_prob"] and c["clip_qkv"] is None
        assert not c["attention_bias"] and not c["tie_word_embeddings"] and c["rope_scaling"] is None


def layer_shapes(c):
    """The layer's weights except the experts, in graph input order."""
    d = [c.dim]
    return {"input_layernorm": d, "self_attn.q_proj": d * 2, "self_attn.k_proj": d * 2, "self_attn.v_proj": d * 2,
            "self_attn.o_proj": d * 2, "self_attn.q_norm": d, "self_attn.k_norm": d,
            "post_attention_layernorm": d, "mlp.gate": [c.experts, c.dim]}


def rest_types(c, rest):
    """A layer's weights except the experts, in graph input order: name -> (dtype, shape)."""
    if rest == 16: return {k: (BF, s) for k, s in layer_shapes(c).items()}
    kept = {k: (BF, s) for k, s in layer_shapes(c).items() if not k.endswith("proj")}; d = c.dim
    return kept | {"qkv": (DType.int8, [3 * d, d]), "qkv scale": (F16, [3 * d, d // 32]), "o": (DType.int8, [d, d]), "o scale": (F16, [d, d // 32])}


def attention(x, w, kv, start, pos, max_len, c, attend=None):
    """`attend(q, kv, start)`, if given, replaces the standard ops between the cache and the last product."""
    n = x.shape[0]; split = lambda t: ops.reshape(t, [n, c.heads, c.head_dim])
    q = rope(split(rms_norm(linear(x, w["self_attn.q_proj"]), w["self_attn.q_norm"], c.eps)), pos, c)
    k = rope(split(rms_norm(linear(x, w["self_attn.k_proj"]), w["self_attn.k_norm"], c.eps)), pos, c)
    v = split(linear(x, w["self_attn.v_proj"]))
    ops.buffer_store_slice(kv, ops.stack([k, v]), [slice(None), (slice(start, start + ops.shape_to_tensor([n])[0]), n)])
    if attend: return linear(ops.reshape(attend(q, kv, start), [n, c.dim]), w["self_attn.o_proj"])
    all_kv = ops.buffer_load(kv)
    q, k, v = (ops.transpose(t, 0, 1) for t in (q, all_kv[0], all_kv[1]))              # [heads, tokens, head_dim]
    score = (q @ ops.transpose(k, 1, 2)).cast(F32) * (c.head_dim ** -0.5)
    seen = ops.range(0, max_len, 1, out_dim=max_len, dtype=DType.int64, device=GPU)
    visible = ops.unsqueeze(ops.unsqueeze(seen, 0) <= ops.unsqueeze(pos, 1), 0)
    score = ops.where(visible, score, ops.constant(-1e30, F32, device=GPU))
    out = ops.softmax(score).cast(BF) @ v
    return linear(ops.reshape(ops.transpose(out, 0, 1), [n, c.dim]), w["self_attn.o_proj"])


def attention_8(x, w, kv, start, pos, c):
    """olmoe.attention with 8-bit weights. One product makes q, k and v."""
    n, d = x.shape[0], c.dim; split = lambda t: ops.reshape(t, [n, c.heads, c.head_dim]); qkv = linear_8(x, w["qkv"], w["qkv scale"])
    q, k = (rope(split(rms_norm(t, w[f"self_attn.{m}_norm"], c.eps)), pos, c) for t, m in ((qkv[:, :d], "q"), (qkv[:, d:2 * d], "k")))
    ops.buffer_store_slice(kv, ops.stack([k, split(qkv[:, 2 * d:])]), [slice(None), (slice(start, start + ops.shape_to_tensor([n])[0]), n)])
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
    y = ops.silu(y[:, :c.ffn]) * y[:, c.ffn:]
    y = matmul(y, down, starts, ids, stats)
    return moe_finalize(y, restore, weight, BF)


def model_graph(c, slots, max_len, bits, rest):
    small = rest_types(c, rest); cpu = DeviceRef.CPU(); gu, dn = [2 * c.ffn, c.dim], [c.dim, c.ffn]; W = WEIGHT[bits]
    per_layer = [BufferType(BF, [2, max_len, c.heads, c.head_dim], GPU), BufferType(W, [slots, *gu], GPU), BufferType(W, [slots, *dn], GPU),
                 TensorType(W, [c.experts, *gu], cpu), TensorType(W, [c.experts, *dn], cpu),
                 *(TensorType(F32, s, GPU) for s in scale_shapes(c, bits)), *(TensorType(t, s, GPU) for t, s in small.values())]
    head = [TensorType(DType.int64, ["tokens"], GPU), TensorType(DType.int64, [], cpu), BufferType(DType.int32, [c.layers, WIDTH], GPU),
            TensorType(BF, [c.vocab, c.dim], GPU), TensorType(BF, [c.dim], GPU), TensorType(WEIGHT[rest], [c.vocab, c.dim], GPU), TensorType(F16, [c.vocab, c.dim // 32], GPU)]
    with Graph("olmoe_cached", input_types=head + per_layer * c.layers, custom_extensions=KERNELS) as g:
        ids, start, state, embed, norm, lm, lm_scale = g.inputs[:7]
        start, n = start.tensor, ids.tensor.shape[0]
        pos = ops.range(0, ops.shape_to_tensor([n])[0], 1, out_dim=n, dtype=DType.int64, device=GPU) + start.to(GPU)
        x = ops.gather(embed.tensor, ids.tensor, axis=0)
        for l in range(c.layers):
            kv, pool_gu, pool_dn, host_gu, host_dn, scale_gu, scale_dn, *others = g.inputs[7 + l * len(per_layer):7 + (l + 1) * len(per_layer)]
            w = {k: v.tensor for k, v in zip(small, others)}
            y = rms_norm(x, w["input_layernorm"], c.eps)
            x = x + (attention_8(y, w, kv.buffer, start, pos, c) if rest == 8 else attention(y, w, kv.buffer, start, pos, max_len, c, attend))
            y = rms_norm(x, w["post_attention_layernorm"], c.eps)
            weight, index = route(y, w["mlp.gate"], c)
            x = x + moe_while_copying(y, weight, index, l, state.buffer, [pool_gu.buffer, pool_dn.buffer], [host_gu.tensor, host_dn.tensor], [scale_gu.tensor, scale_dn.tensor], c)
        x = rms_norm(x, norm.tensor, c.eps); logits = (linear_8(x, lm.tensor, lm_scale.tensor) if rest == 8 else linear(x, lm.tensor)).cast(F32)
        g.output(logits, ops.argmax(logits[-1, :], axis=-1))
    return g
