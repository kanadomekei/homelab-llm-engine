"""Qwen4, one layer at a time, as plainly as possible. Follows Hugging Face's transformers (models/qwen4_moe, Apache 2.0)."""

import numpy as np

from models.shared.gguf import UNPACK

sigmoid = lambda x: 1 / (1 + np.exp(-x))
silu = lambda x: x * sigmoid(x)
length_one = lambda x: x / np.sqrt((x**2).sum(-1, keepdims=True) + 1e-6)


def turned(x, base, count, places=None):
    """x [tokens, ..., d]: of the first `count` numbers, every pair (i, i + count / 2) turns with the token's position."""
    places = np.arange(len(x)) if places is None else places
    angle = places[:, None] * base ** (-np.arange(0, count, 2) / count)
    angle = angle.reshape(len(x), *[1] * (x.ndim - 2), -1)
    a, b = x[..., : count // 2], x[..., count // 2 : count]
    cos, sin = np.cos(angle), np.sin(angle)
    return np.concatenate([a * cos - b * sin, b * cos + a * sin, x[..., count:]], -1).astype(np.float32)


class Plain:
    def __init__(self, f, c):
        self.f, self.c = f, c
        self.meta = lambda k: f.meta["qwen4exp." + k]
        c.budget = 8  # so that a short text is enough to see what the attention leaves out

    def about(self, l):
        return ("linear attention" if self.c.fixed[l] else "attention") + (
            ", pairs" if l == self.c.with_pairs else ""
        )

    def matrix(self, l, name):
        return self.f.floats(f"blk.{l}.{name}.weight")

    def norm(self, x, weight):
        return x / np.sqrt((x**2).mean(-1, keepdims=True) + self.c.eps) * weight

    # What comes in

    def inputs(self, ids):
        """For every token its row of the word table, then what the large table says about its last two and last three tokens."""
        raw, kind = self.f.raw("token_embd.weight")
        words = UNPACK[kind](np.array(raw[ids]))
        table, kind = self.f.raw("per_layer_token_embd.weight")
        end, by = self.meta("ple.eos_token_id"), self.meta("ple.layer_multipliers")
        firsts, sizes, out = self.meta("ple.head_offsets"), self.meta("ple.head_vocab_sizes"), []
        for i in range(len(ids)):
            now = [int(ids[i]), end, end]
            for back in 1, 2:
                if i < back or int(ids[i - back]) == end:
                    break
                now[back] = int(ids[i - back])
            two = now[0] * by[0] ^ now[1] * by[1]
            three = two ^ now[2] * by[2]
            half = len(sizes) // 2
            rows = [firsts[h] + (two if h < half else three) % sizes[h] for h in range(len(sizes))]
            out.append(UNPACK[kind](np.array(table[rows])).reshape(-1))
        return np.concatenate([words, np.array(out)], -1).astype(np.float32)

    def first(self, inputs):
        self.beside = inputs[:, self.c.dim :]
        return np.tile(inputs[:, : self.c.dim], self.c.rows)

    # A layer

    def layer(self, l, x):
        """x [tokens, rows * dim]: a whole conversation from its beginning."""
        x = x.astype(np.float32).reshape(len(x), self.c.rows, self.c.dim)
        if l == self.c.with_pairs:
            x = self.pairs(l, x)
        x = self.around(l, "attn", x, self.linear if self.c.fixed[l] else self.attention)
        return self.around(l, "ffn", x, self.experts).reshape(len(x), -1)

    def around(self, l, name, x, part):
        rows, rank = self.c.rows, self.c.rank
        normed = self.norm(x, self.matrix(l, f"hc_{name}_norm").reshape(rows, -1))
        flat = normed.reshape(len(x), -1)
        both = flat @ self.matrix(l, f"hc_{name}_down_inject").T / rows
        gate = sigmoid(silu(both[:, :rank]) @ self.matrix(l, f"hc_{name}_up").T).reshape(x.shape)
        new = part(l, (gate * normed).mean(1))
        return x + 2 * sigmoid(both[:, rank:])[..., None] * new[:, None]

    def pairs(self, l, x):
        c, norms = (
            self.c,
            {m: self.matrix(l, "ple_norm_" + m).reshape(self.c.rows, -1) for m in ("key", "query", "conv")},
        )
        key = self.norm((self.beside @ self.matrix(l, "ple_key").T).reshape(x.shape), norms["key"])
        like = (key * self.norm(x, norms["query"])).sum(-1, keepdims=True) / np.sqrt(c.dim)
        gate = sigmoid(np.sign(like) * np.sqrt(np.maximum(np.abs(like), 1e-6)))
        said = gate * (self.beside @ self.matrix(l, "ple_value").T)[:, None]
        normed, weight = self.norm(said, norms["conv"]), self.matrix(l, "ple_conv1d")
        mixed = np.zeros_like(said)
        for k in range(weight.shape[1]):
            back = (weight.shape[1] - 1 - k) * c.apart
            mixed[back:] += weight[:, k].reshape(c.rows, -1) * normed[: len(x) - back]
        return x + said + silu(mixed)

    def linear(self, l, x):
        n, d = len(x), 128
        both = x @ self.matrix(l, "attn_qkv_gate").T
        weight, mixed = self.matrix(l, "ssm_conv1d"), np.zeros((n, 64 * d), np.float32)
        for k in range(4):
            mixed[3 - k :] += weight[:, k] * both[: n - 3 + k, : 64 * d]
        q, k, v = np.split(silu(mixed).reshape(n, 64, d), [16, 32], axis=1)
        q, k = (np.tile(length_one(m), (1, 2, 1)) for m in (q / 1, k))
        q /= np.sqrt(d)
        beta, a = np.split(x @ self.matrix(l, "ssm_beta_alpha").T, 2, -1)
        rate, bias = self.f.floats(f"blk.{l}.ssm_a"), self.f.floats(f"blk.{l}.ssm_dt.bias")
        beta, decay = sigmoid(beta), np.exp(rate * np.log1p(np.exp(a + bias)))
        s, out = np.zeros((32, d, d), np.float32), np.zeros((n, 32, d), np.float32)
        for t in range(n):
            s *= decay[t][:, None, None]
            new = v[t] - np.einsum("hvk,hk->hv", s, k[t])
            s += beta[t][:, None, None] * new[:, :, None] * k[t][:, None]
            out[t] = np.einsum("hvk,hk->hv", s, q[t])
        out = self.norm(out, self.matrix(l, "ssm_norm")).reshape(n, -1) * sigmoid(both[:, 64 * d :])
        return out @ self.matrix(l, "ssm_out").T

    def attention(self, l, x):
        c, d, n = self.c, self.c.head_dim[l], len(x)
        base = self.meta("rope.freq_base")
        both = (x @ self.matrix(l, "attn_q").T).reshape(n, c.heads, 2, d)
        k, v = ((x @ self.matrix(l, "attn_" + m).T).reshape(n, -1, d) for m in "kv")
        q = turned(self.norm(both[:, :, 0], self.matrix(l, "attn_q_norm")), base, c.turned)
        k = turned(self.norm(k, self.matrix(l, "attn_k_norm")), base, c.turned)
        k, v = (np.repeat(m, c.heads // c.kv_heads[l], 1) for m in (k, v))
        score = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(d)
        score[:, ~self.seen(l, x, base)] = -np.inf
        share = np.exp(score - score.max(-1, keepdims=True))
        share /= share.sum(-1, keepdims=True)
        out = np.einsum("hqk,khd->qhd", share, v) * sigmoid(both[:, :, 1])
        return out.reshape(n, -1) @ self.matrix(l, "attn_output").T

    def seen(self, l, x, base):
        """[tokens, tokens]: whether each looks at the other."""
        n, blocks = len(x), len(x) // 4
        q = (x @ self.matrix(l, "indexer.q_proj").T).reshape(n, -1, 128)
        k = (x @ self.matrix(l, "indexer.k_proj").T)[: 4 * blocks].reshape(blocks, 4, 128).mean(1)
        q = turned(self.norm(q, self.matrix(l, "indexer.q_norm")), base, 64)
        k = turned(self.norm(k, self.matrix(l, "indexer.k_norm")), base, 64, 4 * np.arange(blocks))
        score = np.maximum(np.einsum("qhd,kd->qhk", q, k), 0).sum(1)
        seen = np.zeros((n, n), bool)
        for t in range(n):
            whole = (t + 1) // 4
            for b in np.argsort(-score[t, :whole], kind="stable")[: self.c.budget]:
                seen[t, 4 * b : 4 * b + 4] = True
            seen[t, 4 * whole : t + 1] = True
        return seen

    def experts(self, l, x):
        score = x @ self.matrix(l, "ffn_gate_inp").T
        share = np.exp(score - score.max(-1, keepdims=True))
        share /= share.sum(-1, keepdims=True)
        chosen = np.argsort(-share)[:, : self.c.k]
        total = np.take_along_axis(share, chosen, -1).sum(-1)
        mlp = lambda y, get: (silu(y @ get("gate").T) * (y @ get("up").T)) @ get("down").T
        out = mlp(x, lambda m: self.matrix(l, f"ffn_{m}_shexp"))
        out *= sigmoid(x @ self.f.floats(f"blk.{l}.ffn_gate_inp_shexp.weight").reshape(-1, 1))
        for e in np.unique(chosen):
            rows = np.nonzero((chosen == e).any(-1))[0]
            out[rows] += (
                mlp(x[rows], lambda m: self.expert(l, m, e)) * (share[rows, e] / total[rows])[:, None]
            )
        return out

    def expert(self, l, name, e):
        raw, kind = self.f.raw(f"blk.{l}.ffn_{name}_exps.weight")
        return UNPACK[kind](np.array(raw[e]))
