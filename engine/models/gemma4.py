"""Gemma 4 26B-A4B from a Q4_0 GGUF file.

How the model is put together comes from MAX's library (Apache 2.0, max.pipelines.architectures.gemma4_modulev3): the layers, norms
and router. Ours are the experts, the attention with its memory, and every large matrix, which all stay in 4 bits.
"""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from max import functional as F
from max.driver import Buffer
from max.dtype import DType
from max.graph import BufferType, BufferValue, DeviceRef, TensorType, TensorValue, ops
from max.nn import Module
from max.nn.kv_cache import MultiKVCacheParams
from max.nn.kv_cache.cache_params import MHAKVCacheParams
from max.nn.outputs import ReturnHiddenStates, ReturnLogits
from max.pipelines.architectures.gemma4_modulev3.gemma4 import Gemma4TextModel
from max.pipelines.architectures.gemma4_modulev3.layers.attention import Gemma4Attention
from max.pipelines.architectures.gemma4_modulev3.layers.rotary_embedding import ProportionalScalingParams
from max.tensor import default_device, default_dtype
from max.tensor.sharding import DeviceMesh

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
    positions,
    rms_norm,
    rope,
    rope_frequencies,
    store,
)
from engine.modules import CachedExperts, Conversation, Dense4, Linear4, Rows, expert_shapes

BETWEEN = (
    F32  # the values from layer to layer; bfloat16 is a little too coarse on long texts (docs/max-model.md)
)

# A layer's small weights: MAX's name -> the file's
SMALL = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "pre_feedforward_layernorm.weight": "ffn_norm.weight",
    "post_feedforward_layernorm_1.weight": "post_ffw_norm_1.weight",
    "moe_block.pre_expert_norm.weight": "pre_ffw_norm_2.weight",
    "post_feedforward_layernorm_2.weight": "post_ffw_norm_2.weight",
    "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
    "moe_block.gate.scale": "ffn_gate_inp.scale",
    "moe_block.gate.gate_score.weight": "ffn_gate_inp.weight",
    "moe_block.gate.per_expert_scale": "ffn_down_exps.scale",
    "layer_scalar": "layer_output_scale.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
}
# A layer's 4-bit matrices: MAX's name, with our parts in -> ours in `layer_matrices`
LARGE = {
    "self_attn.qkv.weight": "qkv",
    "self_attn.o_proj.weight": "o",
    "mlp.gate_up.weight": "gate_up",
    "mlp.down.weight": "down",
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


def kv_shape(c, l, max_len):
    return [2, max_len, c.kv_heads[l], c.head_dim[l]]


def layer_matrices(c, l):
    """The files' names of a layer's 4-bit matrices; those of one entry go one above the other."""
    names = {
        "qkv": [f"attn_{m}" for m in ("qkv" if c.near[l] else "qk")],
        "o": ["attn_output"],
        "gate_up": ["ffn_gate", "ffn_up"],
        "down": ["ffn_down"],
    }
    return {k: [f"blk.{l}.{n}.weight" for n in v] for k, v in names.items()}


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


@F.functional
def attention(
    qkv: TensorValue, q_norm: TensorValue, k_norm: TensorValue, kv: BufferValue, start: TensorValue, l, c
):
    pos, start = positions(start, qkv.shape[0])
    return attention_core(qkv, q_norm.cast(F32), k_norm.cast(F32), kv, start, pos, c, l)


class OwnAttention(Gemma4Attention):
    """Takes over a finished Gemma4Attention and keeps only its two norms."""

    def replace(self, l, c):
        self.l, self.c = l, c
        q, kv = self.q_weight_dim, self.kv_weight_dim
        self.qkv = Linear4(q + (2 if c.near[l] else 1) * kv, c.dim, BF)
        self.o_proj = Linear4(c.dim, q, BETWEEN)
        del self.q_proj, self.k_proj
        if self._has_v_proj:
            del self.v_proj

    def forward(self, x, conversation, *, input_row_offsets):
        kv, norms = conversation.layers[self.l], (self.q_norm.weight, self.k_norm.weight)
        return self.o_proj(attention(self.qkv(x), *norms, kv, conversation.start, self.l, self.c))


def max_config(c, max_len):
    """The sizes from the file under the names MAX's model reads."""
    near, far = c.near.index(True), c.near.index(False)
    kind = {True: "sliding_attention", False: "full_attention"}
    # MAX wants its own memory of the conversation described too, which OwnAttention does not use
    memory = {
        kind[c.near[l]]: MHAKVCacheParams(
            dtype=BF,
            head_dim=c.head_dim[l],
            num_layers=1,
            devices=[GPU],
            n_kv_heads=c.kv_heads[l],
            page_size=128,
        )
        for l in (near, far)
    }
    text = SimpleNamespace(
        quant_config=None,
        hidden_size=c.dim,
        num_attention_heads=c.heads,
        sliding_window_rope_theta=c.theta[True],
        global_rope_theta=c.theta[False],
        max_position_embeddings=max_len,
        head_dim=c.head_dim[near],
        global_head_dim=c.head_dim[far],
        global_rope_scaling=ProportionalScalingParams(0.25),
        vocab_size=c.vocab,
        rms_norm_eps=c.eps,
        final_logit_softcapping=c.cap,
        num_hidden_layers=c.layers,
        layer_types=[kind[s] for s in c.near[: c.layers]],
        enable_moe_block=True,
        num_experts=c.experts,
        top_k_experts=c.k,
        moe_intermediate_size=c.ffn,
        hidden_activation="gelu_tanh",
        intermediate_size=c.dense,
        num_key_value_heads=c.kv_heads[near],
        num_global_key_value_heads=c.kv_heads[far],
        attention_k_eq_v=True,
        sliding_window=c.window,
        return_logits=ReturnLogits.LAST_TOKEN,
        return_hidden_states=ReturnHiddenStates.NONE,
    )
    return SimpleNamespace(
        text_config=text,
        dtype=BF,
        unquantized_dtype=BF,
        tie_word_embeddings=False,
        kv_params=MultiKVCacheParams.from_params(memory),
    )


class Whole(Module):
    """MAX's model with every memory it needs as an input. Returns the logits and the likeliest token."""

    def __init__(self, model, places):
        super().__init__()
        self.model = model
        self.places = lambda: places  # hidden from Module, which looks for weights in its attributes

    def forward(self, rows, offsets, start, *rest):
        n = len(self.model.layers)
        conversation, (state, one, *experts) = Conversation(rest[:n], start), rest[n:]
        for l in range(n):
            self.places()[l] = state, *experts[4 * l : 4 * l + 4], one
        (logits,) = self.model(rows, conversation, conversation, None, offsets, None, None)
        return logits, F.argmax(logits, axis=-1).reshape([1])


def model(c, max_len, dev):
    """MAX's model with our parts put in."""
    mesh, places = DeviceMesh((dev,), (1,), ("tp",)), {}
    with F.lazy(), default_dtype(BETWEEN), default_device(mesh):
        m = Gemma4TextModel(max_config(c, max_len), mesh)
        m.embed_tokens, m.lm_head = Rows(), Linear4(c.vocab, c.dim, F32)
        for l, layer in enumerate(m.layers):
            layer.self_attn.__class__ = OwnAttention
            layer.self_attn.replace(l, c)
            layer.mlp = Dense4(layer.mlp, c.dim, c.dense, BETWEEN)
            layer.moe_block = CachedExperts(layer.moe_block, l, c, places, BETWEEN)
        return Whole(m, places)


class Gemma4(Engine):
    def __init__(self, path, slots=76, max_len=2048, log=print, layers=None, chunk=512, hosts=None):
        """`hosts`: the experts another engine has put in RAM, to use them too instead of reading the file again."""
        self.file = GGUF(path)
        c = Config(self.file)
        c.layers = layers or c.layers
        super().__init__(c, slots, max_len, chunk)
        with timed(log, "compiled"):
            self.compile()
        # in RAM, not read from the disk word by word
        self.words = np.array(self.file.raw("token_embd.weight")[0])
        with timed(log, "experts loaded"):
            self.state = self.put(new_state(c.layers))
            self.load_weights(hosts)
            self.dev.synchronize()

    def compile(self):
        """Builds the model with all its weights in it, except the experts and the word table."""
        whole, weights = model(self.c, self.max_len, self.dev), self.weights()
        wanted = {name for name, _ in whole.parameters}
        assert wanted == weights.keys(), sorted(wanted ^ weights.keys())[:20]
        weights = {k: Buffer.from_numpy(np.ascontiguousarray(v)) for k, v in weights.items()}
        compiled = whole.compile(
            *self.types(), weights=weights, session=self.session, custom_extensions=KERNELS
        )
        self.model = compiled.engine_model

    def types(self):
        """The graph's inputs, in the order `Whole` takes them."""
        c = self.c
        experts = [
            *(BufferType(U8, [self.slots, *s], GPU) for s in expert_shapes(c)),
            *(TensorType(U8, [c.experts, *s], DeviceRef.CPU()) for s in expert_shapes(c)),
        ]
        return [
            TensorType(F32, ["tokens", c.dim], GPU),
            TensorType(DType.uint32, [2], GPU),
            TensorType(DType.int64, [1], GPU),
            *(BufferType(BF, kv_shape(c, l, self.max_len), GPU) for l in range(c.layers)),
            BufferType(DType.int32, [c.layers, WIDTH], GPU),
            TensorType(F32, [1, 1], GPU),
            *experts * c.layers,
        ]

    def weights(self):
        """Under MAX's names."""
        f = self.file
        out = {
            "model.norm.weight": f.floats("output_norm.weight"),
            "model.lm_head.weight": self.matrix("token_embd.weight"),
        }
        for l in range(self.c.layers):
            name, matrices = f"model.layers.{l}.", layer_matrices(self.c, l)
            out |= {name + k: f.floats(f"blk.{l}.{n}") for k, n in SMALL.items()}
            out |= {name + k: self.matrix(*matrices[n]) for k, n in LARGE.items()}
        return out

    def load_weights(self, hosts):
        """Makes the graph's inputs that stay the same from step to step: the experts and the memories."""
        self.pools = []
        experts = [b for l in range(self.c.layers) for part in self.experts(l, hosts) for b in part]
        memory = [self.new_kv(l) for l in range(self.c.layers)]
        self.inputs = [*memory, self.state, self.put(np.ones((1, 1), np.float32)), *experts]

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

    def new_inputs(self, ids, start):
        """The words' rows of the table, where these tokens begin and end, and their position in the conversation.

        The rows are unpacked on the CPU: a few kilobytes, so the table need not be in VRAM twice.
        """
        rows = unpack(*split(self.words[np.array(ids)])) * np.float32(self.c.dim**0.5)
        return rows, np.array([0, len(ids)], np.uint32), np.array([start], np.int64)
