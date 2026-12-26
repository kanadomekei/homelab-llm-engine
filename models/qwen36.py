"""Qwen3.6-35B-A3B from a Q4_K_M GGUF file whose experts are all in Q4_K and whose other matrices are all in 8 bits (ggml-org's).

MAX's library has the smaller Qwen3.5 models without experts (Apache 2.0, max.pipelines.architectures.qwen3_5_modulev3). How a layer is
put together and the norms follow it. Three of four layers have linear attention (kernels/delta.mojo), the others ordinary attention
with a gate. Ours are both kinds of attention with their memories, the experts, and every large matrix.
"""

from types import SimpleNamespace

import numpy as np
from max import functional as F
from max.graph import BufferValue, TensorValue, ops
from max.nn import Module
from max.nn.sequential import ModuleList
from max.pipelines.architectures.gpt_oss_modulev3.gpt_oss import gather_variable_rows
from max.pipelines.architectures.qwen3_5_modulev3.layers.norm import RMSNorm
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import DeviceMesh

from models.shared.borrowed import Borrowed, Whole
from models.shared.gguf import pack_k, split_8
from models.shared.layers import (
    BF,
    DELTA_HEAD,
    DELTA_HEADS,
    DELTA_IN,
    DELTA_KEYS,
    DELTA_MEMORY,
    DELTA_MIXED,
    F32,
    Q4_K,
    SILU,
    attend,
    delta,
    rope_frequencies,
    turn,
)
from models.shared.modules import CachedExperts, Linear8


class Config:
    kind = "qwen35moe"

    def __init__(self, f):
        m = lambda k: f.meta[f"{self.kind}.{k}"]
        assert f.meta["general.architecture"] == self.kind
        self.layers = m("block_count")
        self.dim = m("embedding_length")
        self.experts = m("expert_count")
        self.k = m("expert_used_count")
        self.ffn = m("expert_feed_forward_length")
        self.shared = m("expert_shared_feed_forward_length")
        self.vocab = len(f.meta["tokenizer.ggml.tokens"])
        self.eps = m("attention.layer_norm_rms_epsilon")
        self.heads = m("attention.head_count")
        self.kv_heads = [m("attention.head_count_kv")] * self.layers
        self.head_dim = [m("attention.key_length")] * self.layers
        self.fixed = m("attention.recurrent_layers")  # these have linear attention
        self.fixed_size = DELTA_MEMORY
        self.near, self.window = self.fixed, 0  # which is like a window of no positions (conversations.py)
        sizes = m("ssm.group_count"), m("ssm.time_step_rank"), m("ssm.state_size"), m("ssm.conv_kernel")
        assert sizes == (DELTA_KEYS, DELTA_HEADS, DELTA_HEAD, 4), "kernels/delta.mojo is made for other sizes"
        # Only the first `turned` numbers of a head turn with the position, as pairs (i, i + turned / 2).
        self.turned, d = m("rope.dimension_count"), self.head_dim[0]
        slow = np.zeros((d - self.turned) // 2)
        self.freq = np.append(rope_frequencies(m("rope.freq_base"), self.turned), slow)

    def order(self):
        """Where our kernel wants each number of a query or key: its pairs are (i, i + half a head)."""
        half, d = self.turned // 2, self.head_dim[0]
        rest = np.arange(self.turned, d)
        still = d // 2 - half
        return np.concatenate([np.arange(half), rest[:still], np.arange(half, self.turned), rest[still:]])


# What our parts do between their matrices


@F.functional
def attention(mixed: TensorValue, norms: TensorValue, kv: BufferValue, start: TensorValue, l, c):
    """`mixed`: queries, keys, values, and the gate of every number that comes out."""
    out = c.heads * c.head_dim[l]
    at = out + 2 * c.kv_heads[l] * c.head_dim[l]
    q = turn(mixed[:, :at], kv, start, c.heads, c.freq, norms=norms, norm_values=False)
    y = ops.reshape(attend(q, kv, start), [mixed.shape[0], out])
    return (y.cast(F32) * ops.sigmoid(mixed[:, at:].cast(F32))).cast(BF)


@F.functional
def linear_attention(
    mixed: TensorValue, mix: TensorValue, extra: TensorValue, memory: BufferValue, start: TensorValue, sigmoid
):
    return delta(mixed, memory, mix, extra, start, sigmoid)


# The parts


class Attention(Module):
    def __init__(self, l, c):
        super().__init__()
        self.l, self.c = l, c
        out = c.heads * c.head_dim[l]
        self.mixed = Linear8(2 * out + 2 * c.kv_heads[l] * c.head_dim[l], c.dim, BF)
        self.norms = Tensor.zeros([2 * c.head_dim[l] + 1], dtype=F32)
        self.out = Linear8(c.dim, out, F32)

    def forward(self, x, conversation):
        kv = conversation.layers[self.l]
        return self.out(attention(self.mixed(x), self.norms, kv, conversation.start, self.l, self.c))


class LinearAttention(Module):
    """`sigmoid`: what the output's gate goes through; else SiLU."""

    def __init__(self, l, c, sigmoid=False):
        super().__init__()
        self.l, self.sigmoid = l, sigmoid
        self.mixed = Linear8(DELTA_IN, c.dim, BF)
        self.mix = Tensor.zeros([4, DELTA_MIXED], dtype=F32)
        self.extra = Tensor.zeros([2 * DELTA_HEADS + DELTA_HEAD + 1], dtype=F32)
        self.out = Linear8(c.dim, DELTA_HEADS * DELTA_HEAD, F32)

    def forward(self, x, conversation):
        memory = conversation.layers[self.l]
        start = conversation.start
        return self.out(linear_attention(self.mixed(x), self.mix, self.extra, memory, start, self.sigmoid))


class Router(Module):
    """Which experts a token uses, and how much of each: the `k` likeliest, with shares that add up to 1."""

    def __init__(self, c):
        super().__init__()
        self.k = c.k
        self.weight = Tensor.zeros([c.experts, c.dim], dtype=F32)

    def forward(self, x):
        share, index = F.top_k(F.softmax(x @ self.weight.transpose(0, 1)), self.k)
        return index, share / F.sum(share, axis=-1)


class Experts(Module):
    """The experts from the cache, and one that every token uses, as much as its own gate says."""

    def __init__(self, l, c, places):
        super().__init__()
        self.cached = CachedExperts(SimpleNamespace(gate=Router(c)), l, c, places, F32, SILU, form=Q4_K)
        self.width = c.shared
        self.shared_gate = Tensor.zeros([c.dim, 1], dtype=F32)
        self.shared_gate_up = Linear8(2 * c.shared, c.dim, F32)
        self.shared_down = Linear8(c.dim, c.shared, F32)

    def forward(self, x):
        gate, up = F.split(self.shared_gate_up(x), [self.width, self.width], axis=-1)
        return self.cached(x) + self.shared_down(F.silu(gate) * up) * F.sigmoid(x @ self.shared_gate)


class Layer(Module):
    def __init__(self, l, c, places):
        super().__init__()
        norm = lambda: RMSNorm(c.dim, eps=c.eps, dtype=F32, weight_offset=0.0)
        self.attention_norm, self.experts_norm = norm(), norm()
        self.attention = (LinearAttention if c.fixed[l] else Attention)(l, c)
        self.experts = Experts(l, c, places)

    def forward(self, x, conversation):
        x = x + self.attention(self.attention_norm(x), conversation)
        return x + self.experts(self.experts_norm(x))


class Model(Module):
    def __init__(self, c, places, mesh):
        super().__init__()
        self.mesh = mesh
        self.layers = ModuleList([Layer(l, c, places) for l in range(c.layers)])
        self.norm = RMSNorm(c.dim, eps=c.eps, dtype=F32, weight_offset=0.0)
        self.head = Linear8(c.vocab, c.dim, F32)

    def forward(self, x, conversation, offsets, return_n_logits):
        for layer in self.layers:
            x = layer(x, conversation)
        rows, _ = gather_variable_rows(x, offsets, return_n_logits, self.mesh)
        return self.head(self.norm(rows))


def run(model, rows, conversation, offsets, return_n_logits):
    return model(rows, conversation, offsets, return_n_logits)


def linear_extra(f, blk, eps):
    """`extra` of kernels/delta.mojo, from the file."""
    parts = -f.floats(blk + "ssm_a"), f.floats(blk + "ssm_dt.bias"), f.floats(blk + "ssm_norm.weight")
    return np.append(np.concatenate(parts), eps).astype(np.float32)


# A layer's small weights: ours -> the file's
SMALL = {
    "attention_norm.weight": "attn_norm.weight",
    "experts_norm.weight": "post_attention_norm.weight",
    "experts.cached.gate.weight": "ffn_gate_inp.weight",
}


class Qwen36(Borrowed):
    Config = Config
    working = 250_000
    speculative = True
    pack = staticmethod(pack_k)

    def build(self):
        mesh, places = DeviceMesh((self.dev,), (1,), ("tp",)), {}
        with F.lazy(), default_dtype(F32), default_device(mesh):
            return Whole(Model(self.c, places, mesh), places, run, speculative=True)

    def weights(self):
        f, c = self.file, self.c
        out = {"model.norm.weight": f.floats("output_norm.weight")}

        def matrix(name, *parts):
            """8-bit matrices, one above the other: names in the file, or (weights, scales)."""
            parts = [split_8(np.array(f.raw(p)[0])) if isinstance(p, str) else p for p in parts]
            out[name + ".weight"], out[name + ".scale"] = (np.concatenate(p) for p in zip(*parts))

        def heads(name):
            """An 8-bit matrix with [heads, numbers in a head] rows, as (weights, scales) of that shape."""
            parts = split_8(np.array(f.raw(name)[0]))
            return [p.reshape(-1, c.head_dim[0], p.shape[-1]) for p in parts]

        flat = lambda parts: [p.reshape(-1, p.shape[-1]) for p in parts]
        matrix("model.head", "output.weight")
        order = c.order()
        for l in range(c.layers):
            name, blk = f"model.layers.{l}.", f"blk.{l}."
            out |= {name + k: f.floats(blk + n) for k, n in SMALL.items()}
            out[name + "experts.shared_gate"] = f.floats(blk + "ffn_gate_inp_shexp.weight").reshape(-1, 1)
            matrix(
                name + "experts.shared_gate_up", blk + "ffn_gate_shexp.weight", blk + "ffn_up_shexp.weight"
            )
            matrix(name + "experts.shared_down", blk + "ffn_down_shexp.weight")
            if c.fixed[l]:
                files = "attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"
                matrix(name + "attention.mixed", *(f"{blk}{n}.weight" for n in files))
                matrix(name + "attention.out", blk + "ssm_out.weight")
                out[name + "attention.mix"] = f.floats(blk + "ssm_conv1d.weight").T
                out[name + "attention.extra"] = linear_extra(f, blk, c.eps)
            else:
                # the file has each head's query and then its gate
                both, keys = heads(blk + "attn_q.weight"), heads(blk + "attn_k.weight")
                queries = flat(p[::2][:, order] for p in both)
                gates = flat(p[1::2] for p in both)
                keys = flat(p[:, order] for p in keys)
                matrix(name + "attention.mixed", queries, keys, blk + "attn_v.weight", gates)
                matrix(name + "attention.out", blk + "attn_output.weight")
                norms = [f.floats(f"{blk}attn_{m}_norm.weight")[order] for m in "qk"]
                out[name + "attention.norms"] = np.append(np.concatenate(norms), c.eps).astype(np.float32)
        return out

    def expert_files(self, l):
        name = "blk.{}.ffn_{}_exps.weight".format
        return [name(l, "gate"), name(l, "up")], [name(l, "down")]
