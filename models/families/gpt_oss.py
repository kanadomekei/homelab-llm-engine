"""gpt-oss from an MXFP4 GGUF file.

How a layer is put together follows MAX's library (Apache 2.0, max.pipelines.architectures.gpt_oss_modulev3). The experts stay in MXFP4, as
published, the other large matrices in 8 bits.
"""

import numpy as np
from max import functional as F
from max.graph import BufferValue, TensorValue, ops
from max.nn import Module
from max.tensor import Tensor

from models.shared.gguf import Weights, pack_mx
from models.shared.layers import BF, CLAMPED, F32, MXFP4, attend, rope_frequencies, turn
from models.shared.memories import ALL, WINDOW, Memory
from models.shared.model import Model, Sizes, Stack
from models.shared.modules import CachedExperts, Linear8, norm

# A layer's small weights: our name -> the file's
SMALL = {
    "attention_norm.weight": "attn_norm.weight",
    "experts_norm.weight": "post_attention_norm.weight",
    "attention.sinks": "attn_sinks.weight",
    "attention.out.bias": "attn_output.bias",
    "experts.router.weight": "ffn_gate_inp.weight",
    "experts.router.bias": "ffn_gate_inp.bias",
    "experts.down_bias": "ffn_down_exps.bias",
}


def yarn_frequencies(m, d):
    """Slows the turning of the pairs that turn less than about once in the length the model first learned. Also returns the stretch.

    The ends of the change from full to slowed speed are exact, as in OpenAI's model ("truncate": false); llama.cpp rounds them to whole pairs.
    """
    scale = lambda k: m("rope.scaling." + k)
    base, factor, learned = m("rope.freq_base"), scale("factor"), scale("original_context_length")
    turns = lambda n: (
        d * np.log(learned / (n * 2 * np.pi)) / (2 * np.log(base))
    )  # the pair that turns n times
    low, high = turns(scale("yarn_beta_fast")), turns(scale("yarn_beta_slow"))
    slowed = np.clip((np.arange(d // 2) - low) / (high - low), 0, 1)
    return rope_frequencies(base, d) * (1 - slowed + slowed / factor), 0.1 * np.log(factor) + 1


class Config(Sizes):
    kind = "gpt-oss"

    def __init__(self, f, layers=None):
        super().__init__(f, layers)
        m = self.m
        self.window = m("attention.sliding_window")
        self.near = [l % 2 == 0 for l in range(self.layers)]  # these see only the last `window` tokens
        self.kv_heads = [m("attention.head_count_kv")] * self.layers
        self.head_dim = [m("attention.key_length")] * self.layers
        kinds = [WINDOW if s else ALL for s in self.near]
        self.memories = [Memory(*about) for about in zip(kinds, self.kv_heads, self.head_dim)]
        self.freq, self.stretch = yarn_frequencies(m, self.head_dim[0])


# What our parts do between their matrices


@F.functional
def attention(
    qkv: TensorValue, bias: TensorValue, sinks: TensorValue, kv: BufferValue, start: TensorValue, l, c
):
    window = c.window if c.near[l] else 0
    q = turn(qkv, kv, start, c.heads, c.freq, window, c.stretch, bias=bias)
    return ops.reshape(attend(q, kv, start, window, sinks=sinks), [qkv.shape[0], c.heads * c.head_dim[l]])


# The parts


class Attention(Module):
    """Every head can also look at nothing: `sinks`."""

    def __init__(self, l, c):
        super().__init__()
        self.l, self.c = l, c
        q, kv = c.heads * c.head_dim[l], c.kv_heads[l] * c.head_dim[l]
        self.qkv = Linear8(q + 2 * kv, c.dim, BF)
        self.bias = Tensor.zeros([q + 2 * kv], dtype=F32)
        self.sinks = Tensor.zeros([c.heads], dtype=F32)
        self.out = Linear8(c.dim, q, F32, bias=True)

    def forward(self, x, conversation):
        kv, start = conversation.layers[self.l], conversation.start
        return self.out(attention(self.qkv(x), self.bias, self.sinks, kv, start, self.l, self.c))


class Router(Module):
    """The experts with the `k` highest scores, and their shares among these."""

    def __init__(self, c):
        super().__init__()
        self.k = c.k
        self.weight = Tensor.zeros([c.experts, c.dim], dtype=F32)
        self.bias = Tensor.zeros([c.experts], dtype=F32)

    def forward(self, x):
        score, index = F.top_k(x @ self.weight.transpose(0, 1) + self.bias, self.k)
        return index, F.softmax(score)


class Layer(Module):
    def __init__(self, l, c):
        super().__init__()
        self.attention_norm, self.experts_norm = norm(c), norm(c)
        self.attention = Attention(l, c)
        self.experts = CachedExperts(Router(c), l, c, CLAMPED, MXFP4)

    def forward(self, x, conversation):
        x = x + self.attention(self.attention_norm(x), conversation)
        return x + self.experts(self.experts_norm(x), conversation)


class GptOss(Model):
    Config = Config
    working = 168_000
    pack = staticmethod(pack_mx)

    def stack(self):
        c = self.c
        return Stack(c, [Layer(l, c) for l in range(c.layers)], norm(c))

    def weights(self):
        f, out = self.file, Weights(self.file)
        beside = lambda *names: np.concatenate([f.floats(n) for n in names], -1)
        out["model.last.weight"] = f.floats("output_norm.weight")
        out.matrix("model.head", "output.weight")
        for l in range(self.c.layers):
            name, blk = f"model.layers.{l}.", f"blk.{l}."
            out.floats(name, blk, SMALL)
            out.matrix(name + "attention.qkv", *(f"{blk}attn_{m}.weight" for m in "qkv"))
            out.matrix(name + "attention.out", blk + "attn_output.weight")
            out[name + "attention.bias"] = beside(*(f"{blk}attn_{m}.bias" for m in "qkv"))
            out[name + "experts.gate_up_bias"] = beside(*(f"{blk}ffn_{m}_exps.bias" for m in ("gate", "up")))
        return out
