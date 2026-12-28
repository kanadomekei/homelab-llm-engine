"""Gemma 4 from a Q4_0 GGUF file: 26B-A4B, and 12B, which has no experts.

How a layer is put together follows MAX's library (Apache 2.0, max.pipelines.architectures.gemma4_modulev3). Beside the experts every layer
has an MLP that all tokens go through, and two of its norms are for the results of the two. Without experts there is only that MLP. Every
large matrix stays in 4 bits.
"""

from max import functional as F
from max.nn import Module
from max.nn.norm import rms_norm
from max.tensor import Tensor

from models.gguf.weights import Weights, stacked
from models.graph.definition import Definition
from models.graph.memories import ALL, WINDOW, Memory
from models.graph.modules import CachedExperts, Dense, Linear, norm
from models.graph.operations import BF, F32, attend, rope_frequencies, turn
from models.graph.sizes import Sizes
from models.graph.whole import Stack

# A layer's small weights: our name -> the file's
SMALL = {
    "attention_norm.weight": "attn_norm.weight",
    "attended_norm.weight": "post_attention_norm.weight",
    "dense_norm.weight": "ffn_norm.weight",
    "both_norm.weight": "post_ffw_norm.weight",
    "size": "layer_output_scale.weight",
}
WITH_EXPERTS = {
    "from_dense_norm.weight": "post_ffw_norm_1.weight",
    "experts_norm.weight": "pre_ffw_norm_2.weight",
    "from_experts_norm.weight": "post_ffw_norm_2.weight",
    "experts.router.scale": "ffn_gate_inp.scale",
    "experts.router.weight": "ffn_gate_inp.weight",
    "experts.router.much": "ffn_down_exps.scale",
}


class Config(Sizes):
    kind = "gemma4"

    def __init__(self, f, layers=None):
        super().__init__(f, layers)
        m = self.m
        if m("attention.shared_kv_layers") or m("embedding_length_per_layer_input"):
            raise SystemExit(
                "the small Gemma 4 models (E2B, E4B) are made in another way, which is not here yet"
            )
        self.words_scale = self.dim**0.5
        self.wide = m("feed_forward_length")
        self.cap = m("final_logit_softcapping")
        # Two kinds of layers. A `near` one sees only the last `window` tokens.
        self.near = m("attention.sliding_window_pattern")
        self.window = m("attention.sliding_window")
        self.kv_heads = m("attention.head_count_kv")
        near, far = m("attention.key_length_swa"), m("attention.key_length")
        self.head_dim = [near if s else far for s in self.near]
        kinds = [WINDOW if s else ALL for s in self.near]
        self.memories = [Memory(*about) for about in zip(kinds, self.kv_heads, self.head_dim)][: self.layers]
        self.freq = {
            True: rope_frequencies(m("rope.freq_base_swa"), near),
            False: rope_frequencies(m("rope.freq_base"), far) / f.floats("rope_freqs.weight"),
        }  # far: only the first quarter turns


# The parts


class Attention(Module):
    """In the layers that see everything, the values are the keys before their norm."""

    def __init__(self, l, c):
        super().__init__()
        self.l, self.c, self.near = l, c, c.near[l]
        self.window = c.window if self.near else 0
        q, kv = c.heads * c.head_dim[l], c.kv_heads[l] * c.head_dim[l]
        self.qkv = Linear(q + (2 if c.near[l] else 1) * kv, c.dim, BF, form="q4_0")
        self.norms = Tensor.zeros([2 * c.head_dim[l] + 1], dtype=F32)
        self.out = Linear(c.dim, q, F32, form="q4_0")

    def forward(self, x, conversation):
        c, kv, start = self.c, conversation.layers[self.l], conversation.start
        q = turn(self.qkv(x), kv, start, c.heads, c.freq[self.near], self.window, norms=self.norms)
        return self.out(attend(q, kv, start, self.window, scaled=False))


class Router(Module):
    """The `k` likeliest experts, with shares that add up to 1, each times what its expert always counts."""

    def __init__(self, c):
        super().__init__()
        self.k, self.dim, self.eps = c.k, c.dim, c.eps
        self.scale = Tensor.zeros([c.dim], dtype=F32)
        self.weight = Tensor.zeros([c.experts, c.dim], dtype=F32)
        self.much = Tensor.zeros([c.experts], dtype=F32)

    def forward(self, x):
        x = rms_norm(x, Tensor.ones([self.dim]), self.eps) * self.scale * self.dim**-0.5
        share, index = F.top_k(F.softmax(x @ self.weight.transpose(0, 1)), self.k)
        return index, share / F.sum(share, axis=-1) * F.gather(self.much, index, axis=0)


class Layer(Module):
    def __init__(self, l, c):
        super().__init__()
        self.attention_norm, self.attended_norm = norm(c), norm(c)
        self.attention = Attention(l, c)
        self.dense_norm, self.both_norm = norm(c), norm(c)
        self.dense = Dense(c.dim, c.wide, "gelu")
        self.experts = None
        if l >= c.without:
            self.from_dense_norm = norm(c)
            self.experts_norm, self.from_experts_norm = norm(c), norm(c)
            self.experts = CachedExperts(Router(c), l, c, "gelu")
        self.size = Tensor.zeros([1], dtype=F32)

    def forward(self, x, conversation):
        x = x + self.attended_norm(self.attention(self.attention_norm(x), conversation))
        both = self.dense(self.dense_norm(x))
        if self.experts is not None:
            experts = self.experts(self.experts_norm(x), conversation, asks=x)
            both = self.from_dense_norm(both) + self.from_experts_norm(experts)
        return (x + self.both_norm(both)) * self.size


class Capped(Stack):
    """A stack whose logits stay within `cap`."""

    def __init__(self, c, layers):
        super().__init__(c, layers, norm(c), form="q4_0")
        self.cap = c.cap

    def forward(self, x, conversation, wanted):
        return F.tanh(super().forward(x, conversation, wanted) / self.cap) * self.cap


class Gemma4(Definition):
    Config = Config

    def stack(self):
        c = self.c
        return Capped(c, [Layer(l, c) for l in range(c.layers)])

    def weights(self):
        f, c, out = self.file, self.c, Weights(self.file)
        out["model.last.weight"] = f.floats("output_norm.weight")
        out.as_it_is("model.head", "token_embd.weight")
        for l in range(c.layers):
            name, blk = f"model.layers.{l}.", f"blk.{l}."
            out.floats(name, blk, SMALL if l < c.without else SMALL | WITH_EXPERTS)
            out.as_it_is(
                name + "attention.qkv", *(f"{blk}attn_{m}.weight" for m in ("qkv" if c.near[l] else "qk"))
            )
            out.as_it_is(name + "attention.out", blk + "attn_output.weight")
            out.norms(name + "attention.norms", *(f"{blk}attn_{m}_norm.weight" for m in "qk"), eps=c.eps)
            for ours, files in ("gate_up", ("ffn_gate", "ffn_up")), ("down", ("ffn_down",)):
                out[f"{name}dense.{ours}"] = stacked(f, *(f"{blk}{n}.weight" for n in files))
        return out

    def expert_files(self, l):
        if l < self.c.without:
            return [], []
        return [f"blk.{l}.ffn_gate_up_exps.weight"], [f"blk.{l}.ffn_down_exps.weight"]
