"""Qwen4-35B-A3B from a GGUF file whose experts are all in Q4_K (ggml-org's Q4_K).

Both kinds of attention and the experts are those of Qwen3.6 (qwen36.py). New are three things, which follow Hugging Face's
transformers (models/qwen4_moe, Apache 2.0):

- Between the layers there is not one row of numbers for each token but four (`Mixer`). Every part of a layer gets a mixture of them
  and adds its result to each, as much as the token wants.
- The attention looks at the best 2,048 of the earlier tokens and not at all of them (kernels/attention/chosen.mojo).
- The second layer also gets rows of a table for every token's last two and last three tokens (`Pairs`). The table has 11.5 GB: the
  engine reads the few rows it needs from the disk and hands them in beside the row of the word.
"""

import numpy as np
from max import functional as F
from max.graph import BufferValue, TensorValue, ops
from max.nn import Module
from max.nn.sequential import ModuleList
from max.pipelines.architectures.gpt_oss_modulev3.gpt_oss import gather_variable_rows
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import DeviceMesh

from models import qwen36
from models.qwen36 import Experts, LinearAttention, linear_extra
from models.shared.borrowed import Borrowed, Whole
from models.shared.gguf import pack_k, to_8
from models.shared.layers import BF, F32, attend, choose, mixer_up_mix, turn
from models.shared.modules import Linear8

SHORT = 128  # numbers in a short key, as in kernels/attention/chosen.mojo
SHORT_QUERIES = 4


class Config(qwen36.Config):
    kind = "qwen4exp"

    def __init__(self, f):
        super().__init__(f)
        m = lambda k: f.meta[f"{self.kind}.{k}"]
        self.rows = m("hyper_connection.count")  # of numbers between the layers, for each token
        self.rank = m("hyper_connection.low_rank")
        self.budget = m("attention.indexer.top_k") // 4  # blocks of four tokens that the attention looks at
        sizes = m("attention.indexer.key_length"), m("attention.indexer.head_count")
        assert sizes == (SHORT, SHORT_QUERIES), "kernels/attention/chosen.mojo is made for other sizes"
        (self.with_pairs,) = m("ple.layers")
        self.beside = len(m("ple.head_offsets")) * m("embedding_length_per_layer_input")
        self.apart = m("ple.ngram_size")  # tokens between those that `Pairs` mixes
        self.past = self.apart * (m("ple.conv_kernel") - 1)

    def add_memories(self):
        """After the layers' memories, the short keys of each layer with ordinary attention, and then the numbers that `Pairs` mixes."""
        self.short = {}
        for l in range(self.layers):
            if not self.fixed[l]:
                self.short[l] = self.add(near=False, heads=1, numbers=SHORT)
        self.mixed = self.add(near=True, size=self.past * self.rows * self.dim)

    def add(self, near, heads=0, numbers=0, size=0):
        self.near.append(near)
        self.fixed.append(size > 0)
        self.fixed_size.append(size)
        self.kv_heads.append(heads)
        self.head_dim.append(numbers)
        return len(self.fixed) - 1


# What our parts do between their matrices


def each_norm(x, weight, rows, eps):
    """x [tokens, rows * dim]: every row of a token gets an RMS norm of its own."""
    y = ops.reshape(x, [x.shape[0], rows, int(x.shape[1]) // rows])
    y = y * ops.rsqrt(ops.mean(y * y, axis=-1) + eps)
    return ops.reshape(y, x.shape) * weight


@F.functional
def normed(x: TensorValue, weight: TensorValue, rows, eps):
    return each_norm(x, weight, rows, eps)


@F.functional
def up_mix(x: TensorValue, down: TensorValue, weight: TensorValue, scale: TensorValue, rows):
    return mixer_up_mix(x, down, weight, scale, rows)


@F.functional
def spread(x: TensorValue, new: TensorValue, much: TensorValue):
    """Adds a part's result to every row of its token, `much` [tokens, rows] says how much."""
    n, rows, dim = x.shape[0], int(much.shape[1]), int(new.shape[1])
    by = 2 * ops.sigmoid(much / rows)
    more = ops.reshape(new, [n, 1, dim]) * ops.reshape(by, [n, rows, 1])
    return x + ops.reshape(more, [n, rows * dim])


@F.functional
def attention(
    mixed: TensorValue,
    short: TensorValue,
    norms: TensorValue,
    short_extra: TensorValue,
    kv: BufferValue,
    short_keys: BufferValue,
    start: TensorValue,
    l,
    c,
):
    """`mixed` as in qwen36.py. `short`: the short queries and key, by which each token chooses what it looks at."""
    out = c.heads * c.head_dim[l]
    at = out + 2 * c.kv_heads[l] * c.head_dim[l]
    q = turn(mixed[:, :at], kv, start, c.heads, c.freq, norms=norms, norm_values=False)
    seen = choose(short, short_keys, short_extra, c.freq[: c.turned // 2], start, c.budget)
    y = ops.reshape(attend(q, kv, start, seen=seen), [mixed.shape[0], out])
    return (y.cast(F32) * ops.sigmoid(mixed[:, at:].cast(F32))).cast(BF)


@F.functional
def pairs(
    x: TensorValue,
    key: TensorValue,
    value: TensorValue,
    norms: TensorValue,
    weight: TensorValue,
    memory: BufferValue,
    start: TensorValue,
    c,
):
    """What the table says about the last tokens: added to each row as much as it is like the key, and once more mixed with what was
    said `apart`, 2 and 3 times `apart` tokens ago. `norms` [3, rows * dim]: weights for the key, x and what goes into the mixture.
    """
    n, rows, dim, past = x.shape[0], c.rows, c.dim, c.past
    asked = each_norm(key, norms[0], rows, c.eps) * each_norm(x, norms[1], rows, c.eps)
    like = ops.sum(ops.reshape(asked, [n, rows, dim]), axis=-1) / np.sqrt(dim).astype(np.float32)
    size = ops.sqrt(ops.max(ops.abs(like), ops.constant(1e-6, F32, device=like.device)))
    gate = ops.sigmoid(ops.where(ops.greater(like, 0.0), size, -size))
    said = ops.reshape(ops.reshape(value, [n, 1, dim]) * gate, [n, rows * dim])
    begun = ops.greater(start.to(memory.device), ops.constant(0, start.dtype, device=memory.device))
    before = ops.reshape(ops.buffer_load(memory), [past, rows * dim]) * begun.cast(F32)
    all = ops.concat([before, each_norm(said, norms[2], rows, c.eps)], axis=0)
    shifted = (all[(slice(i, i - past if i < past else None), n), :] for i in range(0, past + 1, c.apart))
    out = sum(some * weight[:, i] for i, some in enumerate(shifted))
    ops.buffer_store(memory, ops.reshape(all[-past:], [past * rows * dim]))
    return x + said + ops.silu(out)


# The parts


class Mixer(Module):
    """Makes one row for each token out of its `rows`, and says how much of a part's result goes to each of them."""

    def __init__(self, c, last=False):
        super().__init__()
        self.rows, self.eps = c.rows, c.eps
        self.weight = Tensor.zeros([c.rows * c.dim], dtype=F32)
        self.down = Linear8(c.rank, c.rows * c.dim, F32)
        self.inject = None if last else Tensor.zeros([c.rows * c.dim, c.rows], dtype=F32)
        self.up = Linear8(c.rows * c.dim, c.rank, F32)

    def forward(self, x):
        x = normed(x, self.weight, self.rows, self.eps)
        one = up_mix(x, self.down(x), self.up.weight, self.up.scale, self.rows)
        return one, None if self.inject is None else x @ self.inject


class Attention(qwen36.Attention):
    def __init__(self, l, c):
        super().__init__(l, c)
        self.short = Linear8((SHORT_QUERIES + 1) * SHORT, c.dim, BF)
        self.short_extra = Tensor.zeros([2 * SHORT + 1], dtype=F32)

    def forward(self, x, conversation):
        l, c, memories = self.l, self.c, conversation.layers
        kv, keys = memories[l], memories[c.short[l]]
        extra = self.norms, self.short_extra
        return self.out(attention(self.mixed(x), self.short(x), *extra, kv, keys, conversation.start, l, c))


class Pairs(Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.key = Linear8(c.rows * c.dim, c.beside, F32)
        self.value = Linear8(c.dim, c.beside, F32)
        self.norms = Tensor.zeros([3, c.rows * c.dim], dtype=F32)
        self.weight = Tensor.zeros([c.rows * c.dim, c.past // c.apart + 1], dtype=F32)

    def forward(self, x, beside, conversation):
        memory = conversation.layers[self.c.mixed]
        key, value = self.key(beside), self.value(beside)
        return pairs(x, key, value, self.norms, self.weight, memory, conversation.start, self.c)


class Layer(Module):
    def __init__(self, l, c, places):
        super().__init__()
        self.pairs = Pairs(c) if l == c.with_pairs else None
        self.before_attention, self.before_experts = Mixer(c), Mixer(c)
        self.attention = LinearAttention(l, c, sigmoid=True) if c.fixed[l] else Attention(l, c)
        self.experts = Experts(l, c, places)

    def forward(self, x, conversation):
        if self.pairs is not None:
            x = self.pairs(x, conversation.beside, conversation)
        one, much = self.before_attention(x)
        x = spread(x, self.attention(one, conversation), much)
        one, much = self.before_experts(x)
        return spread(x, self.experts(one), much)


class Model(Module):
    def __init__(self, c, places, mesh):
        super().__init__()
        self.mesh = mesh
        self.rows, self.dim = c.rows, c.dim
        self.layers = ModuleList([Layer(l, c, places) for l in range(c.layers)])
        self.last = Mixer(c, last=True)
        self.head = Linear8(c.vocab, c.dim, F32)

    def forward(self, x, conversation, offsets, return_n_logits):
        conversation.beside = x[:, self.dim :]
        x = F.concat([x[:, : self.dim]] * self.rows, axis=-1)
        for layer in self.layers:
            x = layer(x, conversation)
        rows, _ = gather_variable_rows(x, offsets, return_n_logits, self.mesh)
        return self.head(self.last(rows)[0])


def run(model, rows, conversation, offsets, return_n_logits):
    return model(rows, conversation, offsets, return_n_logits)


class Qwen4(Borrowed):
    Config = Config
    working = 600_000
    speculative = True
    pack = staticmethod(pack_k)

    def build(self):
        mesh, places = DeviceMesh((self.dev,), (1,), ("tp",)), {}
        with F.lazy(), default_dtype(F32), default_device(mesh):
            return Whole(
                Model(self.c, places, mesh), places, run, memories=len(self.c.fixed), speculative=True
            )

    def weights(self):
        f, c, out = self.file, self.c, {}

        def matrix(name, *files, order=None):
            """8-bit matrices, one above the other; `order`: of the rows."""
            parts = [to_8(f, n) for n in files]
            for k in "weight", "scale":
                a = np.concatenate([p[k] for p in parts])
                out[f"{name}.{k}"] = a if order is None else a[order]

        def mixer(name, files, down, last=False):
            out[name + "weight"] = f.floats(files + "norm.weight")
            matrix(name + "down", files + down, order=None if last else np.arange(c.rank))
            if not last:
                out[name + "inject"] = np.ascontiguousarray(f.floats(files + down)[c.rank :].T)
            matrix(name + "up", files + "up.weight")

        def heads(first, count, step=1):
            """The rows of so many heads, in the order in which our kernel wants a head's numbers."""
            return [first + step * h * c.head_dim[c.full] + c.order() for h in range(count)]

        c.full = c.fixed.index(False) if False in c.fixed[: c.layers] else 0
        mixer("model.last.", "output_hc_", "down.weight", last=True)
        matrix("model.head", "output.weight")
        for l in range(c.layers):
            name, blk = f"model.layers.{l}.", f"blk.{l}."
            mixer(name + "before_attention.", blk + "hc_attn_", "down_inject.weight")
            mixer(name + "before_experts.", blk + "hc_ffn_", "down_inject.weight")
            out[name + "experts.cached.gate.weight"] = f.floats(blk + "ffn_gate_inp.weight")
            out[name + "experts.shared_gate"] = f.floats(blk + "ffn_gate_inp_shexp.weight").reshape(-1, 1)
            matrix(name + "experts.shared_gate_up", *(f"{blk}ffn_{m}_shexp.weight" for m in ("gate", "up")))
            matrix(name + "experts.shared_down", blk + "ffn_down_shexp.weight")
            if l == c.with_pairs:
                matrix(name + "pairs.key", blk + "ple_key.weight")
                matrix(name + "pairs.value", blk + "ple_value.weight")
                norms = [f.floats(f"{blk}ple_norm_{m}.weight") for m in ("key", "query", "conv")]
                out[name + "pairs.norms"] = np.stack(norms)
                out[name + "pairs.weight"] = f.floats(blk + "ple_conv1d.weight")
            if c.fixed[l]:
                matrix(name + "attention.mixed", blk + "attn_qkv_gate.weight", blk + "ssm_beta_alpha.weight")
                matrix(name + "attention.out", blk + "ssm_out.weight")
                out[name + "attention.mix"] = f.floats(blk + "ssm_conv1d.weight").T
                out[name + "attention.extra"] = linear_extra(f, blk, c.eps)
                continue
            # the file has each head's query and then its gate
            d, kv = c.head_dim[l], c.kv_heads[l]
            both, gates = 2 * c.heads * d, [np.arange(d) + (2 * h + 1) * d for h in range(c.heads)]
            order = heads(0, c.heads, 2) + heads(both, kv) + [np.arange(kv * d) + both + kv * d] + gates
            files = (f"{blk}attn_{m}.weight" for m in "qkv")
            matrix(name + "attention.mixed", *files, order=np.concatenate(order))
            matrix(name + "attention.out", blk + "attn_output.weight")
            norms = [f.floats(f"{blk}attn_{m}_norm.weight")[c.order()] for m in "qk"]
            out[name + "attention.norms"] = np.append(np.concatenate(norms), c.eps).astype(np.float32)
            matrix(name + "attention.short", *(f"{blk}indexer.{m}_proj.weight" for m in "qk"))
            norms = [f.floats(f"{blk}indexer.{m}_norm.weight") for m in "qk"]
            out[name + "attention.short_extra"] = np.append(np.concatenate(norms), c.eps).astype(np.float32)
        return out

    def expert_files(self, l):
        name = "blk.{}.ffn_{}_exps.weight".format
        return [name(l, "gate"), name(l, "up")], [name(l, "down")]

    def pairs(self, tensor):
        m = lambda k: self.file.meta[f"{Config.kind}.ple.{k}"]
        return {
            "table": tensor("per_layer_token_embd.weight"),
            "multipliers": m("layer_multipliers"),
            "firsts": m("head_offsets"),
            "sizes": m("head_vocab_sizes"),
            "end": m("eos_token_id"),
        }
