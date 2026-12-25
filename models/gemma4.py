"""Gemma 4 26B-A4B from a Q4_0 GGUF file.

How the model is put together comes from MAX's library (Apache 2.0, max.pipelines.architectures.gemma4_modulev3): the layers, norms
and router. Ours are the experts, the attention with its memory, and every large matrix, which all stay in 4 bits.
"""

from types import SimpleNamespace

import numpy as np
from max import functional as F
from max.graph import BufferValue, TensorValue, ops
from max.nn.kv_cache import MultiKVCacheParams
from max.nn.kv_cache.cache_params import MHAKVCacheParams
from max.nn.outputs import ReturnHiddenStates, ReturnLogits
from max.pipelines.architectures.gemma4_modulev3.gemma4 import Gemma4TextModel
from max.pipelines.architectures.gemma4_modulev3.layers.attention import Gemma4Attention
from max.pipelines.architectures.gemma4_modulev3.layers.rotary_embedding import ProportionalScalingParams
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import DeviceMesh

from models.shared.borrowed import Borrowed, Whole
from models.shared.gguf import pack
from models.shared.layers import BF, F32, GELU, GPU, attend, rope_frequencies, turn
from models.shared.modules import CachedExperts, Dense4, Linear4, Rows

# The values from layer to layer; bfloat16 is a little too coarse on long texts (docs/max-model.md)
BETWEEN = F32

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
}
# A layer's 4-bit matrices: MAX's name, with our parts in -> ours in `layer_matrices`
LARGE = {
    "self_attn.qkv.weight": "qkv",
    "self_attn.o_proj.weight": "o",
    "mlp.gate_up": "gate_up",
    "mlp.down": "down",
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


def layer_matrices(c, l):
    """The files' names of a layer's 4-bit matrices; those of one entry go one above the other."""
    names = {
        "qkv": [f"attn_{m}" for m in ("qkv" if c.near[l] else "qk")],
        "o": ["attn_output"],
        "gate_up": ["ffn_gate", "ffn_up"],
        "down": ["ffn_down"],
    }
    return {k: [f"blk.{l}.{n}.weight" for n in v] for k, v in names.items()}


def attention_core(qkv, norms, kv, start, c, l):
    """What the attention does between its two products. In the layers that see everything, the values are the keys before their norm."""
    near = c.near[l]
    window = c.window if near else 0
    q = turn(qkv, kv, start, c.heads, c.freq[near], window, norms=norms)
    out = attend(q, kv, start, window, scaled=False)
    return ops.reshape(out, [qkv.shape[0], c.heads * c.head_dim[l]])


@F.functional
def attention(qkv: TensorValue, norms: TensorValue, kv: BufferValue, start: TensorValue, l, c):
    return attention_core(qkv, norms, kv, start, c, l)


class OwnAttention(Gemma4Attention):
    """Takes over a finished Gemma4Attention and puts our parts in place of all of its own."""

    def replace(self, l, c):
        self.l, self.c = l, c
        q, kv = self.q_weight_dim, self.kv_weight_dim
        self.qkv = Linear4(q + (2 if c.near[l] else 1) * kv, c.dim, BF)
        self.o_proj = Linear4(c.dim, q, BETWEEN)
        self.norms = Tensor.zeros([2 * c.head_dim[l] + 1], dtype=F32)
        del self.q_proj, self.k_proj, self.q_norm, self.k_norm
        if self._has_v_proj:
            del self.v_proj

    def forward(self, x, conversation, *, input_row_offsets):
        kv = conversation.layers[self.l]
        return self.o_proj(attention(self.qkv(x), self.norms, kv, conversation.start, self.l, self.c))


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
        return_logits=ReturnLogits.VARIABLE,
        return_hidden_states=ReturnHiddenStates.ALL_NORMALIZED,
    )
    return SimpleNamespace(
        text_config=text,
        dtype=BF,
        unquantized_dtype=BF,
        tie_word_embeddings=False,
        kv_params=MultiKVCacheParams.from_params(memory),
    )


def run(model, rows, conversation, offsets, return_n_logits):
    out = model(rows, conversation, conversation, return_n_logits, offsets, None, None)
    return out[1]


def model(c, max_len, dev):
    """MAX's model with our parts put in."""
    mesh, places = DeviceMesh((dev,), (1,), ("tp",)), {}
    with F.lazy(), default_dtype(BETWEEN), default_device(mesh):
        m = Gemma4TextModel(max_config(c, max_len), mesh)
        m.embed_tokens, m.lm_head = Rows(), Linear4(c.vocab, c.dim, F32)
        for l, layer in enumerate(m.layers):
            layer.self_attn.__class__ = OwnAttention
            layer.self_attn.replace(l, c)
            layer.mlp = Dense4(c.dim, c.dense, BETWEEN, GELU)
            layer.moe_block = CachedExperts(layer.moe_block, l, c, places, BETWEEN, GELU)
        return Whole(m, places, run, speculative=True)


class Gemma4(Borrowed):
    Config = Config
    working = 240_000
    speculative = True

    def build(self):
        self.words_scale = self.c.dim**0.5
        return model(self.c, self.max_len, self.dev)

    def weights(self):
        f = self.file
        out = {
            "model.norm.weight": f.floats("output_norm.weight"),
            "model.lm_head.weight": self.matrix("token_embd.weight"),
        }
        for l in range(self.c.layers):
            name, matrices = f"model.layers.{l}.", layer_matrices(self.c, l)
            out |= {name + k: f.floats(f"blk.{l}.{n}") for k, n in SMALL.items()}
            out |= {name + k: self.matrix(*matrices[n]) for k, n in LARGE.items()}
            norms = [f.floats(f"blk.{l}.attn_{m}_norm.weight") for m in "qk"]
            out[name + "self_attn.norms"] = np.append(np.concatenate(norms), self.c.eps).astype(np.float32)
        return out

    def matrix(self, *names):
        """The named 4-bit matrices, one above the other, as the kernels read them."""
        return pack(np.concatenate([np.array(self.file.raw(n)[0]) for n in names]))

    def expert_files(self, l):
        return [f"blk.{l}.ffn_gate_up_exps.weight"], [f"blk.{l}.ffn_down_exps.weight"]
