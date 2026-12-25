"""LFM2.5-24B-A2B from a GGUF file whose experts are all in Q4_0 or all in Q4_K, and whose other matrices are all in Q4_0 or in 8 bits.

MAX's library has only the smaller LFM2 models without experts, in its old style, so the layers are put together here from MAX's parts,
as Hugging Face's transformers does it (Apache 2.0, models/lfm2_moe). Three of four layers have no attention: they mix each token with
the two before it. That needs no operation of our own.
"""

from types import SimpleNamespace

import numpy as np
from max import functional as F
from max.graph import BufferValue, TensorValue, ops
from max.nn import Module
from max.nn.sequential import ModuleList
from max.pipelines.architectures.qwen3_5_modulev3.layers.norm import RMSNorm
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import DeviceMesh

from models.shared.borrowed import Borrowed, Whole
from models.shared.gguf import pack, pack_k, stacked, to_8
from models.shared.layers import BF, F32, Q4_0, Q4_K, SILU, attend, rope_frequencies, turn
from models.shared.modules import CachedExperts, Linear4, Linear8

EXPERTS = {"q4_0": Q4_0, "q4_k": Q4_K}  # the forms that a file can have
MATRICES = {"q4_0": Linear4, "q8_0": Linear8}


class Config:
    def __init__(self, f):
        m = lambda k: f.meta["lfm2moe." + k]
        assert f.meta["general.architecture"] == "lfm2moe"
        self.layers = m("block_count")
        self.dim = m("embedding_length")
        self.experts = m("expert_count")
        self.k = m("expert_used_count")
        self.ffn = m("expert_feed_forward_length")
        self.without = m(
            "leading_dense_block_count"
        )  # the first layers have one large MLP instead of experts
        self.wide = m("feed_forward_length")
        self.vocab = len(f.meta["tokenizer.ggml.tokens"])
        self.eps = m("attention.layer_norm_rms_epsilon")
        self.heads = m("attention.head_count")
        heads = m("attention.head_count_kv")
        self.kv_heads = [h or max(heads) for h in heads]
        self.head_dim = [self.dim // self.heads] * self.layers
        self.freq = rope_frequencies(m("rope.freq_base"), self.head_dim[0])
        self.past = m("shortconv.l_cache") - 1  # tokens before its own that a mixing layer sees
        self.fixed = [h == 0 for h in heads]  # these mix; they remember only the last tokens' numbers
        self.fixed_size = self.past * self.dim
        self.near, self.window = (
            self.fixed,
            0,
        )  # which is like a window of no positions (engine/conversations.mojo)
        self.form = EXPERTS[f.kind(f"blk.{self.without}.ffn_gate_exps.weight")]
        self.matrix = MATRICES[f.kind("blk.0.ffn_gate.weight")]
        assert m("expert_gating_func") == 2, "the router should use a sigmoid"


# What our parts do between their matrices


@F.functional
def attention(qkv: TensorValue, norms: TensorValue, kv: BufferValue, start: TensorValue, l, c):
    q = turn(qkv, kv, start, c.heads, c.freq, norms=norms, norm_values=False)
    return ops.reshape(attend(q, kv, start), [qkv.shape[0], c.heads * c.head_dim[l]])


@F.functional
def mixing(three: TensorValue, weight: TensorValue, memory: BufferValue, start: TensorValue, past):
    """`three`: for every token a gate for what goes in, a gate for what comes out, and the numbers themselves.

    `weight` [dim, past + 1]: how much a number takes of the same one in each of the last tokens, its own token's last.
    `memory`: the gated numbers of the `past` tokens before these. At `start` 0 there are none.
    """
    n, dim = three.shape[0], int(three.shape[1]) // 3
    gate_in, gate_out, x = ops.split(three.cast(F32), [dim] * 3, axis=-1)
    begun = ops.greater(start.to(memory.device), ops.constant(0, start.dtype, device=memory.device))
    before = ops.reshape(ops.buffer_load(memory), [past, dim]) * begun.cast(F32)
    all = ops.concat([before, gate_in * x], axis=0)
    shifted = (all[(slice(i, i - past if i < past else None), n), :] for i in range(past + 1))
    out = sum(rows * weight[:, i] for i, rows in enumerate(shifted))
    ops.buffer_store(memory, ops.reshape(all[-past:], [past * dim]))
    return (gate_out * out).cast(BF)


@F.functional
def route(x: TensorValue, weight: TensorValue, bias: TensorValue, k):
    """The `k` experts with the highest scores. The bias only helps to choose."""
    chosen, index = ops.top_k(ops.sigmoid(x @ ops.transpose(weight, 0, 1)) + bias, k, axis=-1)
    share = chosen - ops.gather(bias, index, axis=0)
    return index, share / (ops.sum(share, axis=-1) + 1e-6)


# The parts


class Attention(Module):
    def __init__(self, l, c):
        super().__init__()
        self.l, self.c = l, c
        out = c.heads * c.head_dim[l]
        self.mixed = c.matrix(out + 2 * c.kv_heads[l] * c.head_dim[l], c.dim, BF)
        self.norms = Tensor.zeros([2 * c.head_dim[l] + 1], dtype=F32)
        self.out = c.matrix(c.dim, out, F32)

    def forward(self, x, conversation):
        kv = conversation.layers[self.l]
        return self.out(attention(self.mixed(x), self.norms, kv, conversation.start, self.l, self.c))


class Mixing(Module):
    def __init__(self, l, c):
        super().__init__()
        self.l, self.past = l, c.past
        self.three = c.matrix(3 * c.dim, c.dim, BF)
        self.weight = Tensor.zeros([c.dim, c.past + 1], dtype=F32)
        self.out = c.matrix(c.dim, c.dim, F32)

    def forward(self, x, conversation):
        memory = conversation.layers[self.l]
        return self.out(mixing(self.three(x), self.weight, memory, conversation.start, self.past))


class Router(Module):
    def __init__(self, c):
        super().__init__()
        self.k = c.k
        self.weight = Tensor.zeros([c.experts, c.dim], dtype=F32)
        self.bias = Tensor.zeros([c.experts], dtype=F32)

    def forward(self, x):
        return route(x, self.weight, self.bias, self.k)


class Dense(Module):
    """The one large MLP of the first layers."""

    def __init__(self, c):
        super().__init__()
        self.width = c.wide
        self.gate_up = c.matrix(2 * c.wide, c.dim, BF)  # wide: in float32 it would take the most room of all
        self.down = c.matrix(c.dim, c.wide, F32)

    def forward(self, x):
        gate, up = F.split(self.gate_up(x), [self.width, self.width], axis=-1)
        return self.down(F.silu(gate) * up)


class Layer(Module):
    def __init__(self, l, c, places):
        super().__init__()
        norm = lambda: RMSNorm(c.dim, eps=c.eps, dtype=F32, weight_offset=0.0)
        self.first_norm, self.second_norm = norm(), norm()
        self.first = (Mixing if c.fixed[l] else Attention)(l, c)
        if l < c.without:
            self.second = Dense(c)
        else:
            self.second = CachedExperts(SimpleNamespace(gate=Router(c)), l, c, places, F32, SILU, form=c.form)

    def forward(self, x, conversation):
        x = x + self.first(self.first_norm(x), conversation)
        return x + self.second(self.second_norm(x))


class Model(Module):
    def __init__(self, c, places):
        super().__init__()
        self.layers = ModuleList([Layer(l, c, places) for l in range(c.layers)])
        self.norm = RMSNorm(c.dim, eps=c.eps, dtype=F32, weight_offset=0.0)
        self.head = Linear8(c.vocab, c.dim, F32)

    def forward(self, x, conversation):
        for layer in self.layers:
            x = layer(x, conversation)
        return self.head(self.norm(x[-1:]))


def run(model, rows, conversation, offsets):
    return model(rows, conversation)


class Lfm25(Borrowed):
    Config = Config
    working = 430_000

    def open(self, path, layers=None):
        super().open(path, layers)
        self.pack = pack_k if self.c.form == Q4_K else pack

    def build(self):
        mesh, places = DeviceMesh((self.dev,), (1,), ("tp",)), {}
        with F.lazy(), default_dtype(F32), default_device(mesh):
            return Whole(Model(self.c, places), places, run, self.c.without)

    def weights(self):
        f, c = self.file, self.c
        out = {"model.norm.weight": f.floats("token_embd_norm.weight")}

        def matrix(name, *files):
            out.update({f"{name}.{k}": a for k, a in stacked(f, *files).items()})

        out |= {f"model.head.{k}": a for k, a in to_8(f, "token_embd.weight").items()}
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
                norms = [f.floats(f"{blk}attn_{m}_norm.weight") for m in "qk"]
                out[name + "first.norms"] = np.append(np.concatenate(norms), c.eps).astype(np.float32)
            if l < c.without:
                matrix(name + "second.gate_up", blk + "ffn_gate.weight", blk + "ffn_up.weight")
                matrix(name + "second.down", blk + "ffn_down.weight")
            else:
                out[name + "second.gate.weight"] = f.floats(blk + "ffn_gate_inp.weight")
                out[name + "second.gate.bias"] = f.floats(blk + "exp_probs_b.bias")
        return out

    def expert_files(self, l):
        if l < self.c.without:
            return [], []
        name = "blk.{}.ffn_{}_exps.weight".format
        return [name(l, "gate"), name(l, "up")], [name(l, "down")]
