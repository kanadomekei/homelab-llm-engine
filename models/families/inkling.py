"""Inkling 2 Mini from a GGUF file whose experts are in NVFP4, those of the last layers in 5 or 8 bits (kept here in 8).

How a layer is put together follows llama.cpp (MIT, src/models/inkling2.cpp and inkling2-loop.cpp). Four things are new:

- The layers in the middle, the core, are gone through three times with the same weights. Each time (a "visit" of a layer) has
  memories of its own, and all three begin with what the layers before the core gave.
- Six layers are a block, and only within it does a layer add to what it gets. Every part of a layer asks for a mixture of the
  blocks' beginnings so far and of what it got (`mix`). From the second time through the core on, the time before is mixed in too (`control`).
- Positions do not turn queries and keys. A table says how much each distance counts, and each head asks for it (kernels/attention/hold.mojo).
- Keys, values, and what attention and experts give are mixed with those of the three tokens before (`convolve`).
"""

import numpy as np
from max import functional as F
from max.graph import BufferValue, TensorValue, ops
from max.nn import Module
from max.tensor import Tensor

from models.families.lfm25 import Router
from models.shared.gguf import Weights, pack_8, pack_nv
from models.shared.layers import BF, F32, NVFP4, Q8_0, SITU, attend, hold, mix_states, mix_tokens, with_gate
from models.shared.memories import ALL, FIXED, WINDOW, Memory
from models.shared.model import Model, Sizes, Stack
from models.shared.modules import CachedExperts, Linear8, norm

EPS = 1e-6  # of the norms without weights
CONTROLS = "q", "k", "v", "ffn"
ASKS = 16  # numbers that say how much a distance counts


class Config(Sizes):
    kind = "inkling2_loop"

    def __init__(self, f, layers=None):
        """`layers`: only so many visits."""
        super().__init__(f)
        m = self.m
        begin, end = m("loop.start"), m("loop.end")
        core = range(begin, end)
        order = [*range(begin), *[*core] * m("loop.count"), *range(end, self.layers)]
        self.visits = order[: layers or len(order)]  # the layer of each
        self.layers = max(self.visits) + 1
        self.core, self.block = core, m("attn_res.block_size")
        self.window = m("attention.sliding_window")
        self.near = m("attention.sliding_window_pattern")
        (self.heads,), self.kv_heads = set(self.heads), m("attention.head_count_kv")
        self.past = m("shortconv.l_cache") - 1  # tokens before its own that are mixed in
        self.padded = m("vocab_size")
        self.head_dim = m("attention.key_length")
        self.limits = [m("attention." + k) for k in ("qk_clip", "relative_clip")] + [
            self.eps,
            m("attention.log_scale_floor"),
        ]
        self.growth = m("attention.log_scale_alpha")
        self.share_scale, self.most = m("expert_weights_scale"), m("final_logit_softcapping")
        self.in_8_bits = {l for l in range(self.layers) if f.kind(f"blk.{l}.ffn_down_exps.weight") != "nvfp4"}
        assert (m("activation.situ_beta"), m("activation.situ_linear_beta")) == (4, 25), "see _swiglu"
        assert m("attention.relative_length") == ASKS
        keys = [Memory(WINDOW if self.near[l] else ALL, self.kv_heads[l], self.head_dim) for l in self.visits]
        mixed = [Memory(FIXED, size=self.past * sum(self.convolved(l))) for l in self.visits]
        self.memories = keys + mixed

    def convolved(self, l):
        """How many numbers of a token are mixed with those before: keys, values, and what attention and experts give."""
        few = self.kv_heads[l] * self.head_dim
        return [few, few, self.dim, self.dim]


# What our parts do between their matrices


@F.functional
def evened(x: TensorValue):
    return x * ops.rsqrt(ops.mean(x * x, axis=-1) + EPS)


@F.functional
def together(*states: TensorValue):
    return ops.stack(list(states), axis=1)


@F.functional
def mix(
    x: TensorValue,
    states: TensorValue,
    asked: TensorValue,
    norm: TensorValue,
    eps,
    row,
    with_x,
    out,
    *control: TensorValue,
):
    """`control`: the bank, what is asked of it, and a `Control`'s matrices, for the row of `asked` that belongs to it."""
    return mix_states(x, states, asked, norm, eps, row=row, with_x=with_x, control=control or None, out=out)


@F.functional
def convolve(
    x: TensorValue,
    memory: BufferValue,
    weight: TensorValue,
    start: TensorValue,
    at,
    head=0,
    *added: TensorValue,
):
    return mix_tokens(x, memory, weight, start, at, head, *added)


@F.functional
def attention(
    mixed: TensorValue,
    keys: TensorValue,
    values: TensorValue,
    kv: BufferValue,
    weights: TensorValue,
    limits: TensorValue,
    table: TensorValue,
    start: TensorValue,
    window,
    c,
):
    """`mixed`: queries, what they ask of distances, the gate of every number that comes out, scores for looking at nothing."""
    out = c.heads * c.head_dim
    gate = out + c.heads * ASKS
    sinks = mixed[:, gate + out : gate + out + c.heads].cast(F32)
    q, asks = hold(mixed, keys, values, kv, start, c.heads, ASKS, weights, limits, window)
    y = attend(q, kv, start, window, sinks=sinks, asks=asks, table=table)
    return with_gate(mixed[:, : gate + out], ops.reshape(y, [mixed.shape[0], out]), gate)


# The parts


class Control(Module):
    """How much of the message from the time before a part takes, and how much of its own it forgets for that."""

    def __init__(self, c):
        super().__init__()
        rank = c.m("loop.gate_rank")
        self.down = Tensor.zeros([rank, 2 * c.dim], dtype=F32)
        self.gain = Tensor.zeros([c.dim, rank], dtype=F32)
        self.forget = Tensor.zeros([c.dim, rank], dtype=F32)


class Controls(Module):
    """What a layer of the core takes from the time before."""

    def __init__(self, c):
        super().__init__()
        self.asked = Tensor.zeros([len(CONTROLS), c.dim], dtype=F32)
        self.q, self.k, self.v, self.ffn = (Control(c) for _ in CONTROLS)

    def of(self, name, bank):
        """For `mix_states`."""
        one = getattr(self, name)
        at = CONTROLS.index(name)
        return bank, self.asked[at : at + 1], one.down, one.gain, one.forget


class Attention(Module):
    def __init__(self, l, c):
        super().__init__()
        self.l, self.c, self.near = l, c, c.near[l]
        out, few = c.heads * c.head_dim, c.kv_heads[l] * c.head_dim
        self.moving = 0 if self.near else c.kv_heads[l] * (c.past + 1)
        self.mixed = Linear8(filled(2 * out + c.heads * (ASKS + 1)), c.dim, BF)
        self.key = Linear8(filled(few + self.moving), c.dim, BF)
        self.value = Linear8(filled(few + self.moving), c.dim, BF)
        self.key_mix = Tensor.zeros([few, c.past + 1], dtype=F32)
        self.value_mix = Tensor.zeros([few, c.past + 1], dtype=F32)
        self.weights = Tensor.zeros([c.heads, c.head_dim + ASKS], dtype=F32)
        self.limits = Tensor.zeros([5], dtype=F32)
        self.table = Tensor.zeros([c.window, ASKS], dtype=F32)
        self.out = Linear8(c.dim, out, BF)

    def forward(self, q, k, v, memory, places, kv, start):
        """`memory`: of the tokens before, this layer's keys and values at `places`."""
        head = 0 if self.near else self.c.head_dim
        k = convolve(self.key(k), memory, self.key_mix, start, places[0], head)
        v = convolve(self.value(v), memory, self.value_mix, start, places[1], head)
        window = self.c.window if self.near else 0
        y = attention(self.mixed(q), k, v, kv, self.weights, self.limits, self.table, start, window, self.c)
        return self.out(y)


class Layer(Module):
    def __init__(self, l, c):
        super().__init__()
        self.l, self.c = l, c
        self.asked = Tensor.zeros([1 if c.near[l] else 3, c.dim], dtype=F32) if l else None
        self.q_norm = norm(c)
        self.k_norm, self.v_norm = (None, None) if c.near[l] else (norm(c), norm(c))
        self.attention = Attention(l, c)
        self.attention_mix = Tensor.zeros([c.dim, c.past + 1], dtype=F32)
        self.experts_asked = Tensor.zeros([1, c.dim], dtype=F32)
        self.experts_norm = norm(c)
        self.experts = CachedExperts(Router(c), l, c, SITU, Q8_0 if l in c.in_8_bits else NVFP4, BF)
        self.experts_mix = Tensor.zeros([c.dim, c.past + 1], dtype=F32)
        self.controls = Controls(c) if l in c.core else None

    def forward(self, x, visit, blocks, bank, conversation):
        """`blocks`: the beginnings of the blocks so far, evened; the last one is x if this layer begins one. `bank`: of the time before, or None."""
        c, l, start = self.c, self.l, conversation.start
        begins, near = l % c.block == 0, c.near[l]
        sizes = c.convolved(l)
        places = [sum(sizes[:i]) for i in range(len(sizes))]
        memory = conversation.layers[len(c.visits) + visit]

        def ask(name, x, asked, norm, row=0, with_x=True, out=BF):
            control = self.controls.of(name, bank) if bank is not None else ()
            return mix(x, blocks, asked, norm.weight, c.eps, row, with_x, out, *control)

        if self.asked is None:
            q = k = v = self.q_norm(x)
        else:
            q = ask("q", x, self.asked, self.q_norm, 0, not begins)
            k = v = q
            if not near or bank is not None:  # else all three are the same
                k = ask("k", x, self.asked, self.k_norm or self.q_norm, 0 if near else 1, not begins)
                v = ask("v", x, self.asked, self.v_norm or self.q_norm, 0 if near else 2, not begins)
        y = self.attention(q, k, v, memory, places, conversation.layers[visit], start)
        y = convolve(y, memory, self.attention_mix, start, places[2], 0, *([] if begins else [x]))
        # in float32: many experts are almost equally good, and a coarse number would change which are chosen
        z = self.experts(ask("ffn", y, self.experts_asked, self.experts_norm, out=F32), conversation)
        return convolve(z, memory, self.experts_mix, start, places[3], 0, y)


class Loop(Stack):
    """Goes through the layers in the order of `visits`."""

    def __init__(self, c, layers):
        super().__init__(c, layers, norm(c), head=lambda _, *more: Linear8(c.padded, *more))
        self.c = c
        self.words_norm = norm(c)
        self.asked = Tensor.zeros([1, c.dim], dtype=F32)

    def forward(self, x, conversation, wanted):
        c = self.c
        x = self.words_norm(x)
        starts, bank, blocks = [], None, None
        for visit, l in enumerate(c.visits):
            if l == c.core.start:
                if visit == l:
                    before, starts_before = x, starts
                else:  # once more
                    bank = together(*starts[len(starts_before) + 1 :], evened(x))
                    x, starts = before, starts_before
            if l == c.core.stop:
                bank = None
            if l % c.block == 0:
                starts = [*starts, evened(x)]
                blocks = together(*starts)
            x = self.layers[l](x, visit, blocks, bank, conversation)
        states = together(*(wanted(s) for s in starts))
        logits = self.head(mix(wanted(x), states, self.asked, self.last.weight, c.eps, 0, True, BF))
        return F.tanh(logits[:, : c.vocab] / c.most) * c.most


def filled(rows):
    """The products make 64 columns at once."""
    return -(-rows // 64) * 64


class Inkling(Model):
    Config = Config
    working = 390_000

    def pack_expert(self, raw, kind):
        return pack_nv(raw) if kind == "nvfp4" else pack_8(raw, kind)

    def expert_files(self, l):
        name = "blk.{}.ffn_{}_exps.weight".format
        return [name(l, "gate_up")], [name(l, "down")]

    def stack(self):
        c = self.c
        return Loop(c, [Layer(l, c) for l in range(c.layers)])

    def weights(self):
        f, c, out = self.file, self.c, Weights(self.file)
        out["model.words_norm.weight"] = f.floats("token_embd_norm.weight")
        out["model.asked"] = f.floats("output_res_query.weight").reshape(1, -1)
        out["model.last.weight"] = f.floats("output_norm.weight")
        out.matrix("model.head", "output.weight")
        for l in range(c.layers):
            name, blk = f"model.layers.{l}.", f"blk.{l}."

            def mixing(ours, theirs, moving=False):
                """What `convolve` multiplies by, with its own number and the root by which all is divided in it."""
                w = f.floats(blk + theirs).copy()
                w[:, -1] += 1
                out[name + ours] = w / np.float32(np.sqrt((2 if moving else 1) * (c.past + 1) + 1))

            far = not c.near[l]
            if l:
                out[name + "asked"] = f.floats(blk + "attn_res_query.weight").reshape(-1, c.dim)
            for ours in "qkv" if far else "q":
                theirs = f"attn_{ours}_inp_norm.weight" if far else "attn_norm.weight"
                out[f"{name}{ours}_norm.weight"] = f.floats(blk + theirs)
            files = [f"{blk}attn_{k}.weight" for k in ("q", "rel", "gate", "sink_proj")]
            out.matrix(name + "attention.mixed", *files, fill=64)
            for ours, k in ("key", "k"), ("value", "v"):
                more = [f"{blk}attn_{k}_conv_proj.weight"] if far else []
                # `moving` is divided by the same root as the rest
                by = [1, 1 / np.sqrt(2 * (c.past + 1) + 1)][: 1 + len(more)]
                out.matrix(name + "attention." + ours, f"{blk}attn_{k}.weight", *more, fill=64, times=by)
                mixing(f"attention.{ours}_mix", f"attn_{k}_conv.weight", moving=far)
            parts = [f.floats(f"{blk}attn_{k}_clip.weight") for k in ("q", "rel")]
            out[name + "attention.weights"] = np.concatenate(parts, -1)
            out[name + "attention.limits"] = np.array([*c.limits, c.growth if far else 0], np.float32)
            out[name + "attention.table"] = f.floats(blk + "attn_rel_bias.weight")
            out.matrix(name + "attention.out", blk + "attn_output.weight")
            mixing("attention_mix", "attn_post_conv.weight")
            out[name + "experts_asked"] = f.floats(blk + "ffn_res_query.weight").reshape(1, -1)
            out[name + "experts_norm.weight"] = f.floats(blk + "ffn_norm.weight")
            out[name + "experts.router.weight"] = f.floats(blk + "ffn_gate_inp.weight")
            out[name + "experts.router.bias"] = f.floats(blk + "exp_probs_b.bias")
            if l not in c.in_8_bits:
                for ours, theirs in ("gate_up_scale", "gate_up"), ("down_scale", "down"):
                    out[f"{name}experts.{ours}"] = f.floats(f"{blk}ffn_{theirs}_exps.scale").reshape(-1, 1)
            mixing("experts_mix", "ffn_post_conv.weight")
            out[name + "experts_mix"] *= np.float32(c.share_scale)
            if l in c.core:
                out[name + "controls.asked"] = f.floats(blk + "loop_msg_query.weight")
                for k in CONTROLS:
                    for part in "down", "gain", "forget":
                        out[f"{name}controls.{k}.{part}"] = f.floats(f"{blk}loop_{k}_ctrl_{part}.weight")
        return out
