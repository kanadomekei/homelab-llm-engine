"""Qwen3.6 written out in NumPy, straight from the formulas: slow, but easy to compare with. Reads the same GGUF file."""

import numpy as np

from engine.gguf import GGUF, unpack_k

silu = lambda x: x / (1 + np.exp(-x))
sigmoid = lambda x: 1 / (1 + np.exp(-x))


class Plain:
    def __init__(self, path):
        self.f = f = GGUF(path)
        self.m = lambda k: f.meta["qwen35moe." + k]
        self.eps = self.m("attention.layer_norm_rms_epsilon")

    def w(self, l, name):
        return self.f.floats(f"blk.{l}.{name}")

    def norm(self, x, weight):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps) * weight

    def linear_attention(self, x, l):
        n, heads, keys, d = len(x), 32, 16, 128
        w = lambda name: self.w(l, name)
        qkv, gate = x @ w("attn_qkv.weight").T, x @ w("attn_gate.weight").T
        beta = sigmoid(x @ w("ssm_beta.weight").T)
        decay = np.exp(w("ssm_a") * np.logaddexp(0, x @ w("ssm_alpha.weight").T + w("ssm_dt.bias")))
        before, mix = np.concatenate([np.zeros((3, qkv.shape[1])), qkv]), w("ssm_conv1d.weight")
        qkv = silu(sum(before[i : i + n] * mix[:, i] for i in range(4))).reshape(n, -1, d)
        q, k, v = np.split(qkv, [keys, 2 * keys], 1)
        # a GGUF file orders the values so that they take the keys in turn: 0 to 15, then 0 to 15 again
        length = lambda a: np.tile(a / np.sqrt((a * a).sum(-1, keepdims=True) + 1e-6), (1, heads // keys, 1))
        q, k, s, out = length(q) / np.sqrt(d), length(k), np.zeros((heads, d, d)), []
        for t in range(n):
            s = s * decay[t][:, None, None]
            new = (v[t] - np.einsum("hvk,hk->hv", s, k[t])) * beta[t][:, None]
            s = s + np.einsum("hv,hk->hvk", new, k[t])
            out.append(np.einsum("hvk,hk->hv", s, q[t]))
        y = self.norm(np.array(out), w("ssm_norm.weight")).reshape(n, -1)
        return (y * silu(gate)) @ w("ssm_out.weight").T

    def attention(self, x, l):
        n, heads, kv_heads, d = len(x), self.m("attention.head_count"), 2, self.m("attention.key_length")
        w = lambda name: self.w(l, name)
        q, gate = np.split((x @ w("attn_q.weight").T).reshape(n, heads, 2 * d), 2, -1)
        k = self.norm((x @ w("attn_k.weight").T).reshape(n, kv_heads, d), w("attn_k_norm.weight"))
        v = (x @ w("attn_v.weight").T).reshape(n, kv_heads, d)
        q, half = self.norm(q, w("attn_q_norm.weight")), self.m("rope.dimension_count") // 2
        angle = np.arange(n)[:, None] / self.m("rope.freq_base") ** (np.arange(half) / half)
        cos, sin = np.cos(angle)[:, None], np.sin(angle)[:, None]

        def turn(a):
            a, b, rest = np.split(a, [half, 2 * half], -1)
            return np.concatenate([a * cos - b * sin, b * cos + a * sin, rest], -1)

        q, k = turn(q), np.repeat(turn(k), heads // kv_heads, 1)
        score = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(d) + np.triu(np.full((n, n), -np.inf), 1)
        score = np.exp(score - score.max(-1, keepdims=True))
        y = np.einsum(
            "hqk,khd->qhd", score / score.sum(-1, keepdims=True), np.repeat(v, heads // kv_heads, 1)
        )
        return (y * sigmoid(gate)).reshape(n, -1) @ w("attn_output.weight").T

    def experts(self, x, l):
        w = lambda name: self.w(l, name)
        down = (silu(x @ w("ffn_gate_shexp.weight").T) * (x @ w("ffn_up_shexp.weight").T)) @ w(
            "ffn_down_shexp.weight"
        ).T
        out = down * sigmoid(x @ w("ffn_gate_inp_shexp.weight"))[:, None]
        score = x @ w("ffn_gate_inp.weight").T
        share = np.exp(score - score.max(-1, keepdims=True))
        share /= share.sum(-1, keepdims=True)
        chosen = np.argsort(-share, -1)[:, : self.m("expert_used_count")]
        share = np.take_along_axis(share, chosen, -1)
        share /= share.sum(-1, keepdims=True)
        raw = [self.f.raw(f"blk.{l}.ffn_{m}_exps.weight")[0] for m in ("gate", "up", "down")]
        for e in np.unique(chosen):
            gate, up, down = (unpack_k(np.array(a[e])) for a in raw)
            t, i = np.nonzero(chosen == e)
            out[t] += share[t, i][:, None] * ((silu(x[t] @ gate.T) * (x[t] @ up.T)) @ down.T)
        return out

    def layer(self, x, l):
        mix = self.linear_attention if self.m("attention.recurrent_layers")[l] else self.attention
        x = x + mix(self.norm(x, self.w(l, "attn_norm.weight")), l)
        return x + self.experts(self.norm(x, self.w(l, "post_attention_norm.weight")), l)

    def __call__(self, ids, layers=None):
        """The logits after the last token."""
        x = unpack_k(np.array(self.f.raw("token_embd.weight")[0][np.array(ids)])).astype(np.float64)
        for l in range(layers or self.m("block_count")):
            x = self.layer(x, l)
        return self.norm(x[-1], self.f.floats("output_norm.weight")) @ self.f.floats("output.weight").T
