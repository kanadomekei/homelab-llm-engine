"""LFM2.5-24B-A2B from a GGUF file whose experts are all in Q4_0 or all in Q4_K, and whose other matrices are all in Q4_0 or in 8 bits.

MAX's library has only the smaller LFM2 models without experts, in its old style, so the layers are put together here from MAX's parts,
as Hugging Face's transformers does it (Apache 2.0, models/lfm2_moe). Three of four layers have no attention: they mix each token with
the two before it. That needs no operation of our own.
"""

from types import SimpleNamespace

from max import functional as F
from max.graph import BufferValue, TensorValue, ops
from max.nn import Module
from max.tensor import Tensor

from models.shared.gguf import Weights, pack, pack_k
from models.shared.layers import BF, F32, Q4_0, Q4_K, SILU, mix_with_last, rope_frequencies
from models.shared.memories import ALL, FIXED, Memory
from models.shared.modules import CachedExperts, Linear4, Linear8
from models.shared.own import Attention, Own, Stack, norm

EXPERTS = {"q4_0": Q4_0, "q4_k": Q4_K}  # the forms that a file can have
MATRICES = {"q4_0": Linear4, "q8_0": Linear8}


class Config:
    def __init__(self, f):
        m = lambda k: f.meta["lfm2moe." + k]
        assert f.meta["general.architecture"] == "lfm2moe"
        self.layers = m("block_count")
        self.dim = m("embedding_length")
        self.experts = m("expert_count")
        self.k = m("expert_used_count")
        self.ffn = m("expert_feed_forward_length")
        self.without = m(
            "leading_dense_block_count"
        )  # the first layers have one large MLP instead of experts
        self.wide = m("feed_forward_length")
        self.vocab = len(f.meta["tokenizer.ggml.tokens"])
        self.eps = m("attention.layer_norm_rms_epsilon")
        self.heads = m("attention.head_count")
        heads = m("attention.head_count_kv")
        self.kv_heads = [h or max(heads) for h in heads]
        self.head_dim = [self.dim // self.heads] * self.layers
        self.freq = rope_frequencies(m("rope.freq_base"), self.head_dim[0])
        self.past = m("shortconv.l_cache") - 1  # tokens before its own that a mixing layer sees
        self.fixed = [h == 0 for h in heads]  # these mix; they remember only the last tokens' numbers
        self.window = 0  # no layer has one
        mixing = Memory(FIXED, size=self.past * self.dim)
        self.memories = [
            mixing if fixed else Memory(ALL, heads, d)
            for fixed, heads, d in zip(self.fixed, self.kv_heads, self.head_dim)
        ]
        self.form = EXPERTS[f.kind(f"blk.{self.without}.ffn_gate_exps.weight")]
        self.matrix = MATRICES[f.kind("blk.0.ffn_gate.weight")]
        assert m("expert_gating_func") == 2, "the router should use a sigmoid"


# What our parts do between their matrices


@F.functional
def mixing(three: TensorValue, weight: TensorValue, memory: BufferValue, start: TensorValue, past):
    """`three`: for every token a gate for what goes in, a gate for what comes out, and the numbers themselves.

    `memory` has the gated numbers of the `past` tokens before these.
    """
    gate_in, gate_out, x = ops.split(three.cast(F32), [int(three.shape[1]) // 3] * 3, axis=-1)
    return (gate_out * mix_with_last(gate_in * x, weight, memory, start, past)).cast(BF)


@F.functional
def route(x: TensorValue, weight: TensorValue, bias: TensorValue, k):
    """The `k` experts with the highest scores. The bias only helps to choose."""
    chosen, index = ops.top_k(ops.sigmoid(x @ ops.transpose(weight, 0, 1)) + bias, k, axis=-1)
    share = chosen - ops.gather(bias, index, axis=0)
    return index, share / (ops.sum(share, axis=-1) + 1e-6)


# The parts


class Mixing(Module):
    def __init__(self, l, c):
        super().__init__()
        self.l, self.past = l, c.past
        self.three = c.matrix(3 * c.dim, c.dim, BF)
        self.weight = Tensor.zeros([c.dim, c.past + 1], dtype=F32)
        self.out = c.matrix(c.dim, c.dim, F32)

    def forward(self, x, conversation):
        memory = conversation.layers[self.l]
        return self.out(mixing(self.three(x), self.weight, memory, conversation.start, self.past))


class Router(Module):
    def __init__(self, c):
        super().__init__()
        self.k = c.k
        self.weight = Tensor.zeros([c.experts, c.dim], dtype=F32)
        self.bias = Tensor.zeros([c.experts], dtype=F32)

    def forward(self, x):
        return route(x, self.weight, self.bias, self.k)


class Dense(Module):
    """The one large MLP of the first layers."""

    def __init__(self, c):
        super().__init__()
        self.width = c.wide
        self.gate_up = c.matrix(2 * c.wide, c.dim, BF)  # wide: in float32 it would take the most room of all
        self.down = c.matrix(c.dim, c.wide, F32)

    def forward(self, x):
        gate, up = F.split(self.gate_up(x), [self.width, self.width], axis=-1)
        return self.down(F.silu(gate) * up)


class Layer(Module):
    def __init__(self, l, c, places):
        super().__init__()
        self.first_norm, self.second_norm = norm(c), norm(c)
        self.first = Mixing(l, c) if c.fixed[l] else Attention(l, c, matrix=c.matrix)
        if l < c.without:
            self.second = Dense(c)
        else:
            self.second = CachedExperts(SimpleNamespace(gate=Router(c)), l, c, places, F32, SILU, form=c.form)

    def forward(self, x, conversation):
        x = x + self.first(self.first_norm(x), conversation)
        return x + self.second(self.second_norm(x))


class Lfm25(Own):
    Config = Config
    working = 435_000

    def open(self, path, layers=None):
        super().open(path, layers)
        self.pack = pack_k if self.c.form == Q4_K else pack

    def stack(self, places, mesh):
        c = self.c
        return Stack(c, [Layer(l, c, places) for l in range(c.layers)], norm(c), mesh)

    def weights(self):
        f, c, out = self.file, self.c, Weights(self.file)
        out["model.last.weight"] = f.floats("token_embd_norm.weight")
        out.matrix("model.head", "token_embd.weight")
        for l in range(c.layers):
            name, blk = f"model.layers.{l}.", f"blk.{l}."
            out[name + "first_norm.weight"] = f.floats(blk + "attn_norm.weight")
            out[name + "second_norm.weight"] = f.floats(blk + "ffn_norm.weight")
            if c.fixed[l]:
                out.as_it_is(name + "first.three", blk + "shortconv.in_proj.weight")
                out.as_it_is(name + "first.out", blk + "shortconv.out_proj.weight")
                out[name + "first.weight"] = f.floats(blk + "shortconv.conv.weight")
            else:
                out.as_it_is(name + "first.mixed", *(f"{blk}attn_{m}.weight" for m in "qkv"))
                out.as_it_is(name + "first.out", blk + "attn_output.weight")
                out.norms(name + "first.norms", *(f"{blk}attn_{m}_norm.weight" for m in "qk"), eps=c.eps)
            if l < c.without:
                out.as_it_is(name + "second.gate_up", blk + "ffn_gate.weight", blk + "ffn_up.weight")
                out.as_it_is(name + "second.down", blk + "ffn_down.weight")
            else:
                out[name + "second.gate.weight"] = f.floats(blk + "ffn_gate_inp.weight")
                out[name + "second.gate.bias"] = f.floats(blk + "exp_probs_b.bias")
        return out
