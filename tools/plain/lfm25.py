"""LFM2.5, one layer at a time, as plainly as possible. Follows Hugging Face's transformers (models/lfm2_moe, Apache 2.0)."""

import numpy as np

from models.shared.gguf import UNPACK

sigmoid = lambda x: 1 / (1 + np.exp(-x))
silu = lambda x: x * sigmoid(x)


def turned(x, base):
    """x [tokens, heads, d]: every pair (i, i + d / 2) turns with the token's position."""
    n, _, d = x.shape
    angle = np.arange(n)[:, None] * base ** (-np.arange(0, d, 2) / d)
    cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]
    a, b = x[..., : d // 2], x[..., d // 2 :]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)


class Plain:
    def __init__(self, f, c):
        self.f, self.c = f, c

    def about(self, l):
        first = "mixing" if self.c.fixed[l] else "attention"
        return first + (", one MLP" if l < self.c.without else ", experts")

    def matrix(self, l, name):
        return self.f.floats(f"blk.{l}.{name}.weight")

    def norm(self, x, weight):
        return x / np.sqrt((x**2).mean(-1, keepdims=True) + self.c.eps) * weight

    def layer(self, l, x):
        """x [tokens, dim]: a whole conversation from its beginning."""
        x = x.astype(np.float32)
        first = self.mixing if self.c.fixed[l] else self.attention
        x = x + first(l, self.norm(x, self.matrix(l, "attn_norm")))
        second = self.dense if l < self.c.without else self.experts
        return x + second(l, self.norm(x, self.matrix(l, "ffn_norm")))

    def mixing(self, l, x):
        gate_in, gate_out, y = np.split(x @ self.matrix(l, "shortconv.in_proj").T, 3, -1)
        y, weight = gate_in * y, self.matrix(l, "shortconv.conv")
        out = weight[:, 2] * y
        out[1:] += weight[:, 1] * y[:-1]
        out[2:] += weight[:, 0] * y[:-2]
        return (gate_out * out) @ self.matrix(l, "shortconv.out_proj").T

    def attention(self, l, x):
        c, d = self.c, self.c.head_dim[l]
        q, k, v = ((x @ self.matrix(l, "attn_" + m).T).reshape(len(x), -1, d) for m in "qkv")
        base = self.f.meta["lfm2moe.rope.freq_base"]
        q = turned(self.norm(q, self.matrix(l, "attn_q_norm")), base)
        k = turned(self.norm(k, self.matrix(l, "attn_k_norm")), base)
        k, v = (np.repeat(m, c.heads // c.kv_heads[l], 1) for m in (k, v))
        score = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(d)
        score[:, np.triu(np.ones(score.shape[1:], bool), 1)] = -np.inf
        share = np.exp(score - score.max(-1, keepdims=True))
        share /= share.sum(-1, keepdims=True)
        return np.einsum("hqk,khd->qhd", share, v).reshape(len(x), -1) @ self.matrix(l, "attn_output").T

    def dense(self, l, x):
        gate, up = (x @ self.matrix(l, "ffn_" + m).T for m in ("gate", "up"))
        return (silu(gate) * up) @ self.matrix(l, "ffn_down").T

    def experts(self, l, x):
        share = sigmoid(x @ self.matrix(l, "ffn_gate_inp").T)
        chosen = np.argsort(-(share + self.f.floats(f"blk.{l}.exp_probs_b.bias")))[:, : self.c.k]
        out = np.zeros_like(x)
        total = np.take_along_axis(share, chosen, -1).sum(-1) + 1e-6
        for e in np.unique(chosen):
            rows = np.nonzero((chosen == e).any(-1))[0]
            y = x[rows]
            y = (silu(y @ self.expert(l, "gate", e).T) * (y @ self.expert(l, "up", e).T)) @ self.expert(
                l, "down", e
            ).T
            out[rows] += y * (share[rows, e] / total[rows])[:, None]
        return out

    def expert(self, l, name, e):
        raw, kind = self.f.raw(f"blk.{l}.ffn_{name}_exps.weight")
        return UNPACK[kind](np.array(raw[e]))
