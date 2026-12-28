"""Inkling 2, one layer at a time, as plainly as possible. Follows llama.cpp (src/models/inkling2.cpp and inkling2-loop.cpp, MIT).

What a layer gets is not only the result of the one before: it mixes the inputs of all blocks so far, and in a later pass also those of
the pass before. All of these are inputs of earlier layers, so `layer` keeps every input it is given.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from models.shared.gguf import UNPACK

sigmoid = lambda x: 1 / (1 + np.exp(-x))
rms = lambda x, eps=1e-6: x / np.sqrt((x**2).mean(-1, keepdims=True) + eps)
WORKERS = 12


def held(x, most):
    """Every row not longer than `most`."""
    return x * most / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), most)


class Plain:
    def __init__(self, f, c):
        self.f, self.c, self.inputs_of = f, c, {}
        self.m = lambda k: f.meta["inkling2_loop." + k]

    def about(self, v):
        l = self.c.visits[v]
        near = self.m("attention.sliding_window_pattern")[l]
        return f"layer {l}, {'near' if near else 'far'} attention"

    def matrix(self, l, name):
        return self.f.floats(f"blk.{l}.{name}.weight")

    def first(self, x):
        return rms(x, self.c.eps) * self.f.floats("token_embd_norm.weight")

    def mix(self, states, query):
        """states: list of [tokens, dim]. query [queries, dim]. Returns [queries, tokens, dim]."""
        states = np.stack([rms(s) for s in states], 1)
        score = np.einsum("tsd,qd->qts", states, np.atleast_2d(query)) / np.float32(np.sqrt(self.c.dim))
        share = np.exp(score - score.max(-1, keepdims=True))
        return np.einsum("qts,tsd->qtd", share / share.sum(-1, keepdims=True), states)

    def convolve(self, x, weight, moving=None):
        """weight [numbers, 4]: how much of the token 3, 2, 1 and 0 before. moving [tokens, heads, 4]: 0, 1, 2 and 3 before."""
        out = x.copy()
        for back in range(4):
            shifted = np.zeros_like(x)
            shifted[back:] = x[: len(x) - back]
            out += shifted * weight[:, 3 - back]
            if moving is not None:
                heads = moving.shape[1]
                out += (shifted.reshape(len(x), heads, -1) * moving[:, :, back, None]).reshape(x.shape)
        return out / np.float32(np.sqrt((1 if moving is None else 2) * 4 + 1))

    def control(self, l, x, message, name):
        both = np.concatenate([rms(x), rms(message)], -1) @ self.matrix(l, f"loop_{name}_ctrl_down").T
        gain, forget = (np.tanh(both @ self.matrix(l, f"loop_{name}_ctrl_{k}").T) for k in ("gain", "forget"))
        return x - forget * x + gain * message

    def layer(self, v, x):
        """x [tokens, dim]: what the layer before returned."""
        c, at = self.c, self.inputs_of
        l, block, begin, end = (
            c.visits[v],
            self.m("attn_res.block_size"),
            self.m("loop.start"),
            self.m("loop.end"),
        )
        turn = (
            (v - begin) // (end - begin) if begin <= v < begin + (end - begin) * self.m("loop.count") else 0
        )
        x = x.astype(np.float32)
        if turn and l == begin:
            self.passed = x  # what the pass before gave
            x = at[begin]  # every pass starts from the same place
        at[v] = x
        # the inputs of the blocks before this layer's, and of its own if it is not the first there
        if l < end:
            first = v - (l - begin) if l >= begin else 0
            starts = [*range(0, min(l, begin), block), *(first + i for i in range(0, l - begin, block))]
        else:
            last = v - l + begin  # where the last pass began
            starts = [*range(0, begin, block), *range(last, last + l - begin, block)]
        blocks = [at[s] for s in starts]
        messages = None
        if turn:
            size = end - begin
            before = v - (l - begin) - size
            bank = [at[before + i] for i in range(block, size, block)] + [self.passed]
            messages = self.mix(bank, self.matrix(l, "loop_msg_query"))
        near = self.m("attention.sliding_window_pattern")[l]
        q = k = w = x
        if l:
            got = self.mix([*blocks, x], self.matrix(l, "attn_res_query"))
            q, k, w = got if len(got) == 3 else (got[0],) * 3
        if turn:
            q, k, w = (self.control(l, y, messages[i], "qkv"[i]) for i, y in enumerate((q, k, w)))
        names = ["attn_norm"] * 3 if near else [f"attn_{i}_inp_norm" for i in "qkv"]
        q, k, w = (rms(y, c.eps) * self.matrix(l, n) for y, n in zip((q, k, w), names))
        y = self.attention(l, q, k, w, near)
        if l % block:
            y = x + y
        else:
            blocks.append(x)
        z = self.mix([*blocks, y], self.matrix(l, "ffn_res_query"))[0]
        if turn:
            z = self.control(l, z, messages[3], "ffn")
        z = self.experts(l, rms(z, c.eps) * self.matrix(l, "ffn_norm"))
        return y + self.convolve(z, self.matrix(l, "ffn_post_conv"))

    def attention(self, l, q_in, k_in, v_in, near):
        n, d, heads, few = len(q_in), 128, self.c.heads, self.c.kv_heads[l]
        q, r = q_in @ self.matrix(l, "attn_q").T, q_in @ self.matrix(l, "attn_rel").T
        moving = lambda x, name: None if near else (x @ self.matrix(l, name).T).reshape(n, few, 4)
        k = self.convolve(
            k_in @ self.matrix(l, "attn_k").T, self.matrix(l, "attn_k_conv"), moving(k_in, "attn_k_conv_proj")
        )
        v = self.convolve(
            v_in @ self.matrix(l, "attn_v").T, self.matrix(l, "attn_v_conv"), moving(v_in, "attn_v_conv_proj")
        )
        q = held(q.reshape(n, heads, d) * self.matrix(l, "attn_q_clip"), self.m("attention.qk_clip"))
        k = held(k.reshape(n, few, d), self.m("attention.qk_clip"))
        v = rms(v.reshape(n, few, d), self.c.eps)
        r = held(r.reshape(n, heads, 16) * self.matrix(l, "attn_rel_clip"), self.m("attention.relative_clip"))
        if not near:
            far = np.log(np.maximum((np.arange(n) + 1) / self.m("attention.log_scale_floor"), 1))
            far = (1 + self.m("attention.log_scale_alpha") * far)[:, None, None].astype(np.float32)
            q, r = q * far, r * far
        k, v = (np.repeat(m, heads // few, 1) for m in (k, v))
        score = np.einsum("qhd,khd->hqk", q, k) / np.float32(np.sqrt(d))
        away = np.arange(n)[:, None] - np.arange(n)
        table = self.matrix(l, "attn_rel_bias")
        table = np.concatenate([table, np.zeros((1, 16), np.float32)])
        by = np.where((away >= 0) & (away < len(table) - 1), away, len(table) - 1)
        score += np.einsum("qhr,qkr->hqk", r, table[by])
        score[:, away < 0] = -np.inf
        if near:
            score[:, away >= self.m("attention.sliding_window")] = -np.inf
        nothing = (q_in @ self.matrix(l, "attn_sink_proj").T).T[..., None]
        score = np.concatenate([nothing, score], -1)
        share = np.exp(score - score.max(-1, keepdims=True))
        share = (share / share.sum(-1, keepdims=True))[..., 1:]
        y = np.einsum("hqk,khd->qhd", share, v).reshape(n, -1) * sigmoid(q_in @ self.matrix(l, "attn_gate").T)
        return self.convolve(y @ self.matrix(l, "attn_output").T, self.matrix(l, "attn_post_conv"))

    def experts(self, l, x):
        share = sigmoid(x @ self.matrix(l, "ffn_gate_inp").T)
        chosen = np.argsort(-(share + self.f.floats(f"blk.{l}.exp_probs_b.bias")))[:, : self.c.k]
        total = np.take_along_axis(share, chosen, -1).sum(-1)
        a, b = self.m("activation.situ_beta"), self.m("activation.situ_linear_beta")

        x, share, total = (a.astype(np.float32) for a in (x, share, total))

        def one(e):
            rows = np.nonzero((chosen == e).any(-1))[0]
            gate, up = np.split(x[rows] @ self.expert(l, "gate_up", e).T, 2, -1)
            y = a * np.tanh(gate / a) * sigmoid(gate) * b * np.tanh(up / b)
            return rows, y @ self.expert(l, "down", e).T * (share[rows, e] / total[rows])[:, None]

        out = np.zeros_like(x)
        with ThreadPoolExecutor(WORKERS) as pool:
            for rows, y in pool.map(one, np.unique(chosen)):
                out[rows] += y
        return out * self.m("expert_weights_scale")

    def expert(self, l, name, e):
        name = f"blk.{l}.ffn_{name}_exps."
        raw, kind = self.f.raw(name + "weight")
        w = UNPACK[kind](np.array(raw[e]))
        return w * self.f.floats(name + "scale")[e] if name + "scale" in self.f.at else w

    def last(self, x):
        """The logits after all layers."""
        begin, end = self.m("loop.start"), self.m("loop.end")
        begun = begin + (self.m("loop.count") - 1) * (end - begin)  # the last pass
        starts = [*range(0, begin, 6), *range(begun, len(self.inputs_of), 6)]
        x = self.mix([*(self.inputs_of[s] for s in starts), x], self.f.floats("output_res_query.weight"))[0]
        x = rms(x, self.c.eps) * self.f.floats("output_norm.weight")
        most = self.m("final_logit_softcapping")
        return (most * np.tanh(x @ self.f.floats("output.weight").T / most))[:, : self.c.vocab]
