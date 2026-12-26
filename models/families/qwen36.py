"""Qwen3.6-35B-A3B from a Q4_K_M GGUF file whose experts are all in Q4_K and whose other matrices are all in 8 bits (ggml-org's).

Three of four layers have linear attention (kernels/attention/delta.mojo), the others ordinary attention with a gate.
"""

from max.nn import Module

from models.families import qwen
from models.families.qwen import Experts, LinearAttention, add_attention, add_common, add_linear
from models.shared.gguf import Weights, pack_k
from models.shared.model import Model, Stack
from models.shared.modules import Attention, norm


class Config(qwen.Config):
    kind = "qwen35moe"


class Layer(Module):
    def __init__(self, l, c):
        super().__init__()
        self.attention_norm, self.experts_norm = norm(c), norm(c)
        self.attention = LinearAttention(l, c) if c.fixed[l] else Attention(l, c, gated=True)
        self.experts = Experts(l, c)

    def forward(self, x, conversation):
        x = x + self.attention(self.attention_norm(x), conversation)
        return x + self.experts(self.experts_norm(x), conversation)


class Qwen36(Model):
    Config = Config
    working = 335_000
    pack = staticmethod(pack_k)

    def stack(self):
        c = self.c
        return Stack(c, [Layer(l, c) for l in range(c.layers)], norm(c))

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
