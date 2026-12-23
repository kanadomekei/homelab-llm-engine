"""OLMoE written as MAX graphs. One graph runs one decoder layer; its weights are inputs, so any layer can use it."""
import json
from pathlib import Path

import numpy as np
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops
from max.nn._graph_ops import grouped_matmul_ragged, moe_create_indices, moe_finalize

BF, F32, GPU = DType.bfloat16, DType.float32, DeviceRef.GPU()


class Config:
    def __init__(self, model):
        c = json.loads((Path(model) / "config.json").read_text())
        self.dim, self.heads, self.layers = c["hidden_size"], c["num_attention_heads"], c["num_hidden_layers"]
        self.experts, self.k, self.ffn = c["num_experts"], c["num_experts_per_tok"], c["intermediate_size"]
        self.vocab, self.eps, self.theta = c["vocab_size"], c.get("rms_norm_eps", 1e-5), c["rope_theta"]  # 1e-5: the transformers default; this config leaves it out
        self.head_dim = self.dim // self.heads
        assert c["num_key_value_heads"] == self.heads and not c["norm_topk_prob"] and c["clip_qkv"] is None
        assert not c["attention_bias"] and not c["tie_word_embeddings"] and c["rope_scaling"] is None


class Weights:
    """Reads bfloat16 tensors from the safetensors files as uint16 arrays (NumPy has no bfloat16)."""

    def __init__(self, model):
        self.at = {}
        for f in sorted(Path(model).glob("*.safetensors")):
            with open(f, "rb") as h:
                n = int.from_bytes(h.read(8), "little"); head = json.loads(h.read(n))
            data = np.memmap(f, np.uint8, "r", offset=8 + n)
            for name, t in head.items():
                if name != "__metadata__":
                    assert t["dtype"] == "BF16"; self.at[name] = data, t

    def __getitem__(self, name):
        data, t = self.at[name]; a, b = t["data_offsets"]
        return data[a:b].view(np.uint16).reshape(t["shape"])

    def experts(self, i, c, into=None):
        """Layer i as `[experts, 2 * ffn, dim]` (gate above up) and `[experts, dim, ffn]` (down). Fills the arrays `into` if given."""
        gate_up, down = into or (np.empty((c.experts, 2 * c.ffn, c.dim), np.uint16), np.empty((c.experts, c.dim, c.ffn), np.uint16))
        for e in sorted(range(c.experts), key=str):             # the order in the file: far fewer seeks on a hard disk
            p = f"model.layers.{i}.mlp.experts.{e}."
            down[e] = self[p + "down_proj.weight"]
            gate_up[e, :c.ffn], gate_up[e, c.ffn:] = self[p + "gate_proj.weight"], self[p + "up_proj.weight"]
        return gate_up, down


def layer_shapes(c):
    """The layer's weights except the experts, in graph input order."""
    d = [c.dim]
    return {"input_layernorm": d, "self_attn.q_proj": d * 2, "self_attn.k_proj": d * 2, "self_attn.v_proj": d * 2,
            "self_attn.o_proj": d * 2, "self_attn.q_norm": d, "self_attn.k_norm": d,
            "post_attention_layernorm": d, "mlp.gate": [c.experts, c.dim]}


def rms_norm(x, w, eps):
    x32 = x.cast(F32)
    return (x32 * ops.rsqrt(ops.mean(x32 * x32, axis=-1) + eps)).cast(x.dtype) * w


def linear(x, w):
    return x @ ops.transpose(w, 0, 1)


def rope(x, pos, c):                                           # x: [tokens, heads, head_dim], pairs are (i, i + half)
    half = c.head_dim // 2
    freq = ops.constant((1.0 / c.theta ** (np.arange(0, c.head_dim, 2) / c.head_dim)).astype(np.float32), F32, device=GPU)
    angle = ops.unsqueeze(ops.outer(pos.cast(F32), freq), 1)
    cos, sin, x = ops.cos(angle), ops.sin(angle), x.cast(F32)
    a, b = x[:, :, :half], x[:, :, half:]
    return ops.concat([a * cos - b * sin, b * cos + a * sin], axis=-1).cast(BF)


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


def route(x, gate, c):
    prob = ops.softmax(linear(x, gate).cast(F32))
    weight, index = ops.top_k(prob, c.k)
    return weight, index.cast(DType.int32)


def moe(x, weight, index, gate_up, down, c, matmul=grouped_matmul_ragged):
    """`index` picks rows of gate_up and down: expert numbers here, cache slots in stage 3."""
    order, starts, restore, ids, stats = moe_create_indices(ops.reshape(index, [-1]), int(gate_up.shape[0]))
    y = ops.gather(x, (order // c.k).cast(DType.int32), axis=0)
    y = matmul(y, gate_up, starts, ids, stats)
    y = ops.silu(y[:, :c.ffn]) * y[:, c.ffn:]
    y = matmul(y, down, starts, ids, stats)
    return moe_finalize(y, restore, weight, BF)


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


class Runtime:
    def __init__(self, model):
        self.c, self.w, self.dev = Config(model), Weights(model), Accelerator()
        self.session = InferenceSession(devices=[self.dev])

    def load(self, graph): return self.session.init(self.session.compile(graph))
    def bf16(self, a): return Buffer.from_numpy(np.ascontiguousarray(a)).view(BF).to(self.dev)
    def small_weights(self, i): return [self.bf16(self.w[f"model.layers.{i}.{n}.weight"]) for n in layer_shapes(self.c)]

    def new_kv(self, max_len):
        """Must start at zero: attention gives unused rows weight 0, but 0 * NaN from stale memory is still NaN."""
        return self.bf16(np.zeros((2, max_len, self.c.heads, self.c.head_dim), np.uint16))
