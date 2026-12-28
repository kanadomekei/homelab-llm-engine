"""LFM2.5-24B-A2B from a GGUF file. Matrices other than the experts' are computed in Q4_0 if all are in that form, else in 8 bits.

MAX's library has only the smaller LFM2 models without experts, in its old style, so the layers are put together here from MAX's parts,
as Hugging Face's transformers does it (Apache 2.0, models/lfm2_moe). Three of four layers have no attention: they mix each token with
the two before it. That needs no operation of our own.
"""

from max import functional as F
from max.nn import Module
from max.tensor import Tensor

from models.gguf.weights import Weights
from models.graph.definition import Definition
from models.graph.memories import ALL, FIXED, Memory
from models.graph.modules import Attention, CachedExperts, Linear, TopRouter, norm
from models.graph.operations import BF, F32, mix_with_last, rope_frequencies
from models.graph.sizes import Sizes
from models.graph.whole import Stack


class Config(Sizes):
    kind = "lfm2moe"

    def __init__(self, f, layers=None):
        super().__init__(f, layers)
        m = self.m
        self.without = m(
            "leading_dense_block_count"
        )  # the first layers have one large MLP instead of experts
        self.wide = m("feed_forward_length")
        heads = m("attention.head_count_kv")
        self.kv_heads = [h or max(heads) for h in heads]
        self.head_dim = [self.dim // self.heads] * self.layers
        self.freq = rope_frequencies(m("rope.freq_base"), self.head_dim[0])
        self.past = m("shortconv.l_cache") - 1  # tokens before its own that a mixing layer sees
        self.fixed = [h == 0 for h in heads]  # these mix; they remember only the last tokens' numbers
        mixing = Memory(FIXED, size=self.past * self.dim)
        self.memories = [
            mixing if fixed else Memory(ALL, heads, d)
            for fixed, heads, d in zip(self.fixed, self.kv_heads, self.head_dim)
        ]
        self.form = (
            "q4_0" if f.kind("blk.0.ffn_gate.weight") == "q4_0" else "q8_0"
        )  # of all matrices but the experts'
        assert m("expert_gating_func") == 2, "the router should use a sigmoid"


# The parts


class Mixing(Module):
    """Mixes each token with the ones before it. Its first matrix gives, for every token, a gate for what goes in, one for what comes out, and
    the numbers themselves. The memory has the gated numbers of the `past` tokens before these."""

    def __init__(self, l, c):
        super().__init__()
        self.l, self.dim, self.past = l, c.dim, c.past
        self.three = Linear(3 * c.dim, c.dim, BF, form=c.form)
        self.weight = Tensor.zeros([c.dim, c.past + 1], dtype=F32)
        self.out = Linear(c.dim, c.dim, F32, form=c.form)

    def forward(self, x, conversation):
        memory = conversation.layers[self.l]
        gate_in, gate_out, x = F.split(F.cast(self.three(x), F32), [self.dim] * 3, axis=-1)
        mixed = mix_with_last(gate_in * x, self.weight, memory, conversation.start, self.past)
        return self.out(gate_out * mixed)


class Dense(Module):
    """The one large MLP of the first layers."""

    def __init__(self, c):
        super().__init__()
        self.width = c.wide
        self.gate_up = Linear(
            2 * c.wide, c.dim, BF, form=c.form
        )  # wide: in float32 it would take the most room of all
        self.down = Linear(c.dim, c.wide, F32, form=c.form)

    def forward(self, x, conversation):
        gate, up = F.split(self.gate_up(x), [self.width, self.width], axis=-1)
        return self.down(F.silu(gate) * up)


class Layer(Module):
    def __init__(self, l, c):
        super().__init__()
        self.first_norm, self.second_norm = norm(c), norm(c)
        self.first = Mixing(l, c) if c.fixed[l] else Attention(l, c, form=c.form)
        if l < c.without:
            self.second = Dense(c)
        else:
            self.second = CachedExperts(TopRouter(c), l, c, "silu")

    def forward(self, x, conversation):
        x = x + self.first(self.first_norm(x), conversation)
        return x + self.second(self.second_norm(x), conversation)


class Lfm25(Definition):
    Config = Config

    def stack(self):
        c = self.c
        return Stack(c, [Layer(l, c) for l in range(c.layers)], norm(c))

    def weights(self):
        f, c, out = self.file, self.c, Weights(self.file)
        matrix = out.as_it_is if c.form == "q4_0" else out.matrix
        out["model.last.weight"] = f.floats("token_embd_norm.weight")
        out.matrix("model.head", "token_embd.weight")
        for l in range(c.layers):
            name, blk = f"model.layers.{l}.", f"blk.{l}."
            out[name + "first_norm.weight"] = f.floats(blk + "attn_norm.weight")
            out[name + "second_norm.weight"] = f.floats(blk + "ffn_norm.weight")
            if c.fixed[l]:
                matrix(name + "first.three", blk + "shortconv.in_proj.weight")
                matrix(name + "first.out", blk + "shortconv.out_proj.weight")
                out[name + "first.weight"] = f.floats(blk + "shortconv.conv.weight")
            else:
                matrix(name + "first.mixed", *(f"{blk}attn_{m}.weight" for m in "qkv"))
                matrix(name + "first.out", blk + "attn_output.weight")
                out.norms(name + "first.norms", *(f"{blk}attn_{m}_norm.weight" for m in "qk"), eps=c.eps)
            if l < c.without:
                matrix(name + "second.gate_up", blk + "ffn_gate.weight", blk + "ffn_up.weight")
                matrix(name + "second.down", blk + "ffn_down.weight")
            else:
                out[name + "second.router.weight"] = f.floats(blk + "ffn_gate_inp.weight")
                out[name + "second.router.bias"] = f.floats(blk + "exp_probs_b.bias")
        return out
