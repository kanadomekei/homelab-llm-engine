"""Gemma 4 26B-A4B from a Q4_0 GGUF file: its sizes, its layers as a MAX graph, and the engine that runs it.

All large matrices stay in 4 bits.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from max.driver import Buffer
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

from engine.cache import WIDTH, new_state, pinned
from engine.engine import Engine, timed
from engine.gguf import GGUF, pack, split, unpack
from engine.layers import (
    BF,
    F32,
    GPU,
    KERNELS,
    U8,
    attend,
    linear_4,
    moe_while_copying,
    positions,
    rms_norm,
    rope,
    rope_frequencies,
    store,
)

# A layer's small weights: our name -> the file's
NORMS = {
    "attn_norm": "attn_norm.weight",
    "attn_post": "post_attention_norm.weight",
    "ffn_norm": "ffn_norm.weight",
    "ffn_post": "post_ffw_norm_1.weight",
    "moe_norm": "pre_ffw_norm_2.weight",
    "moe_post": "post_ffw_norm_2.weight",
    "both_post": "post_ffw_norm.weight",
    "route_scale": "ffn_gate_inp.scale",
}
SMALL = NORMS | {
    "q_norm": "attn_q_norm.weight",
    "k_norm": "attn_k_norm.weight",
    "gate": "ffn_gate_inp.weight",
    "expert_scale": "ffn_down_exps.scale",
    "out_scale": "layer_output_scale.weight",
}


class Config:
    def __init__(self, f):
        m = lambda k: f.meta["gemma4." + k]
        assert f.meta["general.architecture"] == "gemma4"
        assert m("attention.shared_kv_layers") == 0 and m("embedding_length_per_layer_input") == 0
        self.layers = m("block_count")
        self.dim = m("embedding_length")
        self.dense = m("feed_forward_length")
        self.experts = m("expert_count")
        self.k = m("expert_used_count")
        self.ffn = m("expert_feed_forward_length")
        self.vocab = len(f.meta["tokenizer.ggml.tokens"])
        self.eps = m("attention.layer_norm_rms_epsilon")
        self.cap = m("final_logit_softcapping")
        # Two kinds of layers. A `near` one sees only the last `window` tokens.
        self.near = m("attention.sliding_window_pattern")
        self.window = m("attention.sliding_window")
        self.heads = m("attention.head_count")
        self.kv_heads = m("attention.head_count_kv")
        near, far = m("attention.key_length_swa"), m("attention.key_length")
        self.head_dim = [near if s else far for s in self.near]
        self.theta = {True: m("rope.freq_base_swa"), False: m("rope.freq_base")}
        self.freq = {
            True: rope_frequencies(self.theta[True], near),
            False: rope_frequencies(self.theta[False], far) / f.floats("rope_freqs.weight"),
        }  # far: only the first quarter turns


def packed(rows, columns):
    """The shape of a 4-bit matrix with its scales, in bytes."""
    return [rows, columns * 9 // 16]


def expert_shapes(c):
    """An expert's two matrices: gate above up, and down."""
    return packed(2 * c.ffn, c.dim), packed(c.dim, c.ffn)


def kv_shape(c, l, max_len):
    return [2, max_len, c.kv_heads[l], c.head_dim[l]]


def layer_types(c, l):
    """Layer l's weights except the experts, in graph input order: name -> (dtype, shape)."""
    q, kv = c.heads * c.head_dim[l], c.kv_heads[l] * c.head_dim[l]
    return {n: (F32, [c.dim]) for n in NORMS} | {
        "q_norm": (F32, [c.head_dim[l]]),
        "k_norm": (F32, [c.head_dim[l]]),
        "gate": (F32, [c.experts, c.dim]),
        "expert_scale": (F32, [c.experts]),
        "out_scale": (F32, [1]),
        "qkv": (U8, packed(q + (2 if c.near[l] else 1) * kv, c.dim)),
        "o": (U8, packed(c.dim, q)),
        "gate_up": (U8, packed(2 * c.dense, c.dim)),
        "down": (U8, packed(c.dim, c.dense)),
    }


def layer_matrices(c, l):
    """The files' names of the 4-bit matrices in `layer_types`; those of one entry go one above the other."""
    names = {
        "qkv": [f"attn_{m}" for m in ("qkv" if c.near[l] else "qk")],
        "o": ["attn_output"],
        "gate_up": ["ffn_gate", "ffn_up"],
        "down": ["ffn_down"],
    }
    return {k: [f"blk.{l}.{n}.weight" for n in v] for k, v in names.items()}


def attention(x, w, kv, start, pos, c, l):
    qkv = linear_4(x, w["qkv"])
    out = attention_core(qkv, w["q_norm"], w["k_norm"], kv, start, pos, c, l)
    return linear_4(out, w["o"])


def attention_core(qkv, q_norm, k_norm, kv, start, pos, c, l):
    """What the attention does between its two products. In the layers that see everything, the values are the keys before their norm."""
    n, h, d, near = qkv.shape[0], c.heads, c.head_dim[l], c.near[l]
    g = c.kv_heads[l]
    split_heads = lambda t, heads: ops.reshape(t, [n, heads, d]).cast(F32)
    k = split_heads(qkv[:, h * d : (h + g) * d], g)
    v = split_heads(qkv[:, (h + g) * d :], g) if near else k
    q = rope(rms_norm(split_heads(qkv[:, : h * d], h), q_norm, c.eps), pos, c.freq[near])
    k = rope(rms_norm(k, k_norm, c.eps), pos, c.freq[near])
    v = rms_norm(v, ops.constant(1.0, F32, device=GPU), c.eps).cast(BF)
    store(kv, k, v, start)
    out = attend(q, kv, start, c.window if near else 0, scaled=False)
    return ops.reshape(out, [n, h * d])


def route(x, w, c):
    """The experts each token uses, and how much of each."""
    x = rms_norm(x, w["route_scale"], c.eps) * c.dim**-0.5
    weight, index = ops.top_k(ops.softmax(x @ ops.transpose(w["gate"], 0, 1)), c.k)
    index = index.cast(DType.int32)
    return weight / ops.sum(weight, axis=-1) * ops.gather(w["expert_scale"], index, axis=0), index


def dense(x, w, c):
    """The ordinary part beside the experts."""
    a = linear_4(x, w["gate_up"]).cast(F32)
    gate = ops.gelu(a[:, : c.dense], approximate="tanh")
    return linear_4((gate * a[:, c.dense :]).cast(BF), w["down"])


def layer(x, w, kv, start, pos, l, state, pools, hosts, one, c):
    """`x` is float32 between the layers; each product takes bfloat16."""
    norm = lambda t, name: rms_norm(t.cast(F32), w[name], c.eps)
    x = x + norm(attention(norm(x, "attn_norm").cast(BF), w, kv, start, pos, c, l), "attn_post")
    a = dense(norm(x, "ffn_norm").cast(BF), w, c)
    weight, index = route(x, w, c)
    b = norm(x, "moe_norm").cast(BF)
    b = moe_while_copying(b, weight, index, l, state, pools, hosts, [one] * 2, c, gelu=True)
    return (x + norm(norm(a, "ffn_post") + norm(b, "moe_post"), "both_post")) * w["out_scale"]


def model_graph(c, slots, max_len, trace=False):
    """`trace` also returns what every layer hands on, for finding errors."""
    types = [layer_types(c, l) for l in range(c.layers)]
    per_layer = [
        [
            BufferType(BF, kv_shape(c, l, max_len), GPU),
            *(BufferType(U8, [slots, *s], GPU) for s in expert_shapes(c)),
            *(TensorType(U8, [c.experts, *s], DeviceRef.CPU()) for s in expert_shapes(c)),
            *(TensorType(t, s, GPU) for t, s in types[l].values()),
        ]
        for l in range(c.layers)
    ]
    head = [
        TensorType(F32, ["tokens", c.dim], GPU),
        TensorType(DType.int64, [1], GPU),
        BufferType(DType.int32, [c.layers, WIDTH], GPU),
        TensorType(F32, [1, 1], GPU),
        TensorType(F32, [c.dim], GPU),
        TensorType(U8, packed(c.vocab, c.dim), GPU),
    ]
    with Graph("gemma4", input_types=head + sum(per_layer, []), custom_extensions=KERNELS) as g:
        x, start, state, one, norm, words = g.inputs[: len(head)]
        x, seen, at = x.tensor, [], len(head)
        pos, start = positions(start.tensor, x.shape[0])
        for l in range(c.layers):
            kv, pool_a, pool_b, host_a, host_b, *others = g.inputs[at : at + len(per_layer[l])]
            at += len(per_layer[l])
            w = {k: v.tensor for k, v in zip(types[l], others)}
            pools, hosts = [pool_a.buffer, pool_b.buffer], [host_a.tensor, host_b.tensor]
            x = layer(x, w, kv.buffer, start, pos, l, state.buffer, pools, hosts, one.tensor, c)
            seen.append(x)
        last = rms_norm(x[-1:, :], norm.tensor, c.eps).cast(BF)
        logits = ops.tanh(linear_4(last, words.tensor).cast(F32) / c.cap) * c.cap
        g.output(logits, ops.argmax(logits[-1, :], axis=-1), *([ops.stack(seen)] if trace else []))
    return g


class Gemma4(Engine):
    def __init__(
        self, path, slots=76, max_len=2048, log=print, layers=None, chunk=512, trace=False, hosts=None
    ):
        """`hosts`: the experts another engine has put in RAM, to use them too instead of reading the file again."""
        self.file = GGUF(path)
        c = Config(self.file)
        c.layers = layers or c.layers
        super().__init__(c, slots, max_len, chunk)
        with timed(log, "compiled"):
            self.compile(trace)
        self.words = np.array(
            self.file.raw("token_embd.weight")[0]
        )  # in RAM, not read from the disk word by word
        with timed(log, "weights loaded"):
            self.state = self.put(new_state(c.layers))
            self.load_weights(hosts)
            self.dev.synchronize()

    def compile(self, trace):
        self.model = self.load(model_graph(self.c, self.slots, self.max_len, trace))

    def load_weights(self, hosts):
        f = self.file
        norm, words = self.put(f.floats("output_norm.weight")), self.put(self.matrix("token_embd.weight"))
        self.inputs, self.pools = [self.state, self.put(np.ones((1, 1), np.float32)), norm, words], []
        for l in range(self.c.layers):
            pool, host = self.experts(l, hosts)
            small = (self.put(f.floats(f"blk.{l}.{n}")) for n in SMALL.values())
            large = (self.put(self.matrix(*names)) for names in layer_matrices(self.c, l).values())
            self.inputs += [self.new_kv(l), *pool, *host, *small, *large]

    def matrix(self, *names):
        """The named 4-bit matrices, one above the other, as the kernels read them."""
        return pack(np.concatenate([np.array(self.file.raw(n)[0]) for n in names]))

    def new_kv(self, l):
        return self.put_bf16(np.zeros(kv_shape(self.c, l, self.max_len), np.uint16))

    def experts(self, l, hosts=None):
        """Layer l's empty slots in VRAM and all its experts in pinned RAM, both also added to `pools`."""
        host = (
            hosts[l]
            if hosts
            else [self.read_experts(f"blk.{l}.ffn_{m}_exps.weight") for m in ("gate_up", "down")]
        )
        pool = [Buffer(U8, [self.slots, *h.shape[1:]], device=self.dev) for h in host]
        self.pools.append((pool, host))
        return pool, host

    def read_experts(self, name):
        raw = self.file.raw(name)[0]
        host = pinned(self.dev, U8, list(raw.shape))
        into = host.to_numpy()
        with ThreadPoolExecutor(3) as work:
            list(work.map(lambda e: pack(np.array(raw[e]), into[e]), range(self.c.experts)))
        return host

    def feed(self, ids):
        """The words' rows of the table, unpacked on the CPU: a few kilobytes, so the table need not be in VRAM twice."""
        rows = self.words[np.array(ids)]
        return Buffer.from_numpy(unpack(*split(rows)) * np.float32(self.c.dim**0.5))
