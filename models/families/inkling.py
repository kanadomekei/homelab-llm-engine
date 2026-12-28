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
from models.gguf.weights import Weights
from models.parts.definition import Definition, Sizes, Stack
from models.parts.layers import BF, F32, SITU, attend, hold, mix_states, mix_tokens, with_gate
from models.parts.memories import ALL, FIXED, WINDOW, Memory
from models.parts.modules import CachedExperts, Linear8, norm

EPS = 1e-6  # of the norms without weights
ASKED = "q", "k", "v"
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
    with_x,
    out,
    asks,
    *control: TensorValue,
):
    """`asks`: how many mixtures. `control`: the bank, and what a `Control` has."""
    return tuple(
        mix_states(x, states, asked, norm, eps, with_x=with_x, control=control or None, out=out, asks=asks)
    )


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
    """How much of the message from the time before a layer of the core takes, and how much of its own it forgets for that: for as many
    questions as `asks`, one above the other."""

    def __init__(self, c, asks):
        super().__init__()
        rank = c.m("loop.gate_rank")
        self.asked = Tensor.zeros([asks, c.dim], dtype=F32)
        self.down = Tensor.zeros([asks * rank, 2 * c.dim], dtype=F32)
        self.gain = Tensor.zeros([asks * c.dim, rank], dtype=F32)
        self.forget = Tensor.zeros([asks * c.dim, rank], dtype=F32)

    def of(self, bank):
        """For `mix_states`."""
        return bank, self.asked, self.down, self.gain, self.forget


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
        kinds = 1 if c.near[l] else len(ASKED)  # else queries, keys and values begin with the same
        self.asked = Tensor.zeros([kinds, c.dim], dtype=F32) if l else None
        self.norms = Tensor.zeros([kinds, c.dim], dtype=F32) if l else norm(c)
        self.attention = Attention(l, c)
        self.attention_mix = Tensor.zeros([c.dim, c.past + 1], dtype=F32)
        self.experts_asked = Tensor.zeros([1, c.dim], dtype=F32)
        self.experts_norm = Tensor.zeros([1, c.dim], dtype=F32)
        self.experts = CachedExperts(Router(c), l, c, SITU, BF)
        self.experts_mix = Tensor.zeros([c.dim, c.past + 1], dtype=F32)
        core = l in c.core
        self.control, self.experts_control = (Control(c, len(ASKED)), Control(c, 1)) if core else (None, None)

    def forward(self, x, visit, blocks, bank, conversation):
        """`blocks`: the beginnings of the blocks so far, evened; the last one is x if this layer begins one. `bank`: of the time before, or None."""
        c, l, start = self.c, self.l, conversation.start
        begins, near = l % c.block == 0, c.near[l]
        sizes = c.convolved(l)
        places = [sum(sizes[:i]) for i in range(len(sizes))]
        memory = conversation.layers[len(c.visits) + visit]

        def ask(x, asked, norms, control, asks=1, with_x=True, out=BF):
            more = control.of(bank) if bank is not None else ()
            return mix(x, blocks, asked, norms, c.eps, with_x, out, asks, *more)

        if self.asked is None:
            q = k = v = self.norms(x)
        elif near and bank is None:
            q = k = v = ask(x, self.asked, self.norms, None, with_x=not begins)[0]
        else:
            q, k, v = ask(x, self.asked, self.norms, self.control, len(ASKED), not begins)
        y = self.attention(q, k, v, memory, places, conversation.layers[visit], start)
        y = convolve(y, memory, self.attention_mix, start, places[2], 0, *([] if begins else [x]))
        # in float32: many experts are almost equally good, and a coarse number would change which are chosen
        z = ask(y, self.experts_asked, self.experts_norm, self.experts_control, out=F32)[0]
        z = self.experts(z, conversation)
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
        logits = self.head(mix(wanted(x), states, self.asked, self.last.weight, c.eps, True, BF, 1)[0])
        return F.tanh(logits[:, : c.vocab] / c.most) * c.most


def filled(rows):
    """The products make 64 columns at once."""
    return -(-rows // 64) * 64


class Inkling(Definition):
    Config = Config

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
            norms = [f"attn_{k}_inp_norm.weight" for k in ASKED] if far else ["attn_norm.weight"]
            norms = np.stack([f.floats(blk + n) for n in norms])
            out[name + ("norms" if l else "norms.weight")] = norms if l else norms[0]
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
            out[name + "experts_norm"] = f.floats(blk + "ffn_norm.weight").reshape(1, -1)
            out[name + "experts.router.weight"] = f.floats(blk + "ffn_gate_inp.weight")
            out[name + "experts.router.bias"] = f.floats(blk + "exp_probs_b.bias")
            if c.forms[l] == "nvfp4":
                for ours, theirs in ("gate_up_scale", "gate_up"), ("down_scale", "down"):
                    out[f"{name}experts.{ours}"] = f.floats(f"{blk}ffn_{theirs}_exps.scale").reshape(-1, 1)
            mixing("experts_mix", "ffn_post_conv.weight")
            out[name + "experts_mix"] *= np.float32(c.share_scale)
            if l in c.core:
                asked = f.floats(blk + "loop_msg_query.weight")  # the experts' is the last
                for ours, kinds in ("control", ASKED), ("experts_control", ["ffn"]):
                    out[f"{name}{ours}.asked"] = asked[:3] if kinds == ASKED else asked[3:]
                    for part in "down", "gain", "forget":
                        files = [f.floats(f"{blk}loop_{k}_ctrl_{part}.weight") for k in kinds]
                        out[f"{name}{ours}.{part}"] = np.concatenate(files)
        return out
