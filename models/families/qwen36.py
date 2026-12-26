"""Qwen3.6-35B-A3B from a Q4_K_M GGUF file whose experts are all in Q4_K and whose other matrices are all in 8 bits (ggml-org's).

MAX's library has the smaller Qwen3.5 models without experts (Apache 2.0, max.pipelines.architectures.qwen3_5_modulev3). How a layer is
put together and the norms follow it. Three of four layers have linear attention (kernels/attention/delta.mojo), the others ordinary attention
with a gate. Ours are both kinds of attention with their memories, the experts, and every large matrix.
"""

from types import SimpleNamespace

import numpy as np
from max import functional as F
from max.graph import BufferValue, TensorValue
from max.nn import Module
from max.tensor import Tensor

from models.shared.gguf import Weights, pack_k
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
    delta,
    rope_frequencies,
)
from models.shared.memories import ALL, FIXED, Memory
from models.shared.modules import CachedExperts, Linear8
from models.shared.own import Attention, Own, Stack, norm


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
        self.window = 0  # no layer has one
        linear = Memory(FIXED, size=DELTA_MEMORY)
        self.memories = [
            linear if fixed else Memory(ALL, heads, d)
            for fixed, heads, d in zip(self.fixed, self.kv_heads, self.head_dim)
        ]
        sizes = m("ssm.group_count"), m("ssm.time_step_rank"), m("ssm.state_size"), m("ssm.conv_kernel")
        assert sizes == (DELTA_KEYS, DELTA_HEADS, DELTA_HEAD, 4), (
            "kernels/attention/delta.mojo is made for other sizes"
        )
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

    def row_order(self, l):
        """The rows of the file's matrices for queries, keys and values, one above the other, as our attention wants them: the file has
        each head's query and then its gate."""
        d, kv, inside = self.head_dim[l], self.kv_heads[l], self.order()
        both = 2 * self.heads * d
        queries = [2 * h * d + inside for h in range(self.heads)]
        keys = [both + h * d + inside for h in range(kv)]
        values = [np.arange(kv * d) + both + kv * d]
        gates = [(2 * h + 1) * d + np.arange(d) for h in range(self.heads)]
        return np.concatenate(queries + keys + values + gates)


# What our parts do between their matrices


@F.functional
def linear_attention(
    mixed: TensorValue, mix: TensorValue, extra: TensorValue, memory: BufferValue, start: TensorValue, sigmoid
):
    return delta(mixed, memory, mix, extra, start, sigmoid)


# The parts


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
        self.attention_norm, self.experts_norm = norm(c), norm(c)
        self.attention = LinearAttention(l, c) if c.fixed[l] else Attention(l, c, gated=True)
        self.experts = Experts(l, c, places)

    def forward(self, x, conversation):
        x = x + self.attention(self.attention_norm(x), conversation)
        return x + self.experts(self.experts_norm(x))


def add_common(out, name, blk):
    """The experts' weights but their matrices, which are the same in Qwen4."""
    out[name + "experts.cached.gate.weight"] = out.file.floats(blk + "ffn_gate_inp.weight")
    out[name + "experts.shared_gate"] = out.file.floats(blk + "ffn_gate_inp_shexp.weight").reshape(-1, 1)
    out.matrix(name + "experts.shared_gate_up", *(f"{blk}ffn_{m}_shexp.weight" for m in ("gate", "up")))
    out.matrix(name + "experts.shared_down", blk + "ffn_down_shexp.weight")


def add_linear(out, name, blk, eps, files):
    """The weights of a layer's linear attention. `files`: the parts of its first matrix."""
    f = out.file
    out.matrix(name + "attention.mixed", *(f"{blk}{n}.weight" for n in files))
    out.matrix(name + "attention.out", blk + "ssm_out.weight")
    out[name + "attention.mix"] = f.floats(blk + "ssm_conv1d.weight").T
    # `extra` of kernels/attention/delta.mojo
    parts = -f.floats(blk + "ssm_a"), f.floats(blk + "ssm_dt.bias"), f.floats(blk + "ssm_norm.weight")
    out[name + "attention.extra"] = np.append(np.concatenate(parts), eps).astype(np.float32)


def add_attention(out, name, blk, l, c):
    """The weights of a layer's ordinary attention."""
    out.matrix(name + "attention.mixed", *(f"{blk}attn_{m}.weight" for m in "qkv"), order=c.row_order(l))
    out.matrix(name + "attention.out", blk + "attn_output.weight")
    norms = (f"{blk}attn_{m}_norm.weight" for m in "qk")
    out.norms(name + "attention.norms", *norms, eps=c.eps, order=c.order())


class Qwen36(Own):
    Config = Config
    working = 335_000
    pack = staticmethod(pack_k)

    def stack(self, places, mesh):
        c = self.c
        return Stack(c, [Layer(l, c, places) for l in range(c.layers)], norm(c), mesh)

    def weights(self):
        f, c, out = self.file, self.c, Weights(self.file)
        out["model.last.weight"] = f.floats("output_norm.weight")
        out.matrix("model.head", "output.weight")
        for l in range(c.layers):
            name, blk = f"model.layers.{l}.", f"blk.{l}."
            out[name + "attention_norm.weight"] = f.floats(blk + "attn_norm.weight")
            out[name + "experts_norm.weight"] = f.floats(blk + "post_attention_norm.weight")
            add_common(out, name, blk)
            if c.fixed[l]:
                add_linear(out, name, blk, c.eps, ("attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"))
            else:
                add_attention(out, name, blk, l, c)
        return out
