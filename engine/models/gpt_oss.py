"""gpt-oss from an MXFP4 GGUF file.

How the model is put together comes from MAX's library (Apache 2.0, max.pipelines.architectures.gpt_oss_modulev3): the layers, norms
and router. Ours are the experts (MXFP4, as published), the attention with its memory, and the output, which stay in 8 bits.
"""

from types import SimpleNamespace

import numpy as np
from max import functional as F
from max.graph import BufferValue, TensorValue, ops
from max.nn.kv_cache import MultiKVCacheParams
from max.nn.kv_cache.cache_params import MHAKVCacheParams
from max.nn.outputs import ReturnLogits
from max.nn.rope_scaling import YarnScalingParams
from max.pipelines.architectures.gpt_oss_modulev3.gpt_oss import GptOssTextModel
from max.pipelines.architectures.gpt_oss_modulev3.layers.attention import GptOssAttention
from max.tensor import default_device, default_dtype
from max.tensor.sharding import DeviceMesh

from engine.borrowed import Borrowed, Whole
from engine.gguf import pack_mx, split_8, unpack_8
from engine.layers import BF, CLAMPED, F32, GPU, attend, positions, rope, rope_frequencies, store
from engine.modules import CachedExperts, Linear8, Rows

KINDS = {True: "sliding_attention", False: "full_attention"}

# A layer's small weights: MAX's name, with our parts in -> the file's
SMALL = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "self_attn.sinks": "attn_sinks.weight",
    "self_attn.o_proj.bias": "attn_output.bias",
    "mlp.gate.gate_score.weight": "ffn_gate_inp.weight",
    "mlp.gate.gate_score.bias": "ffn_gate_inp.bias",
    "mlp.down_bias": "ffn_down_exps.bias",
}


def yarn_frequencies(m, d, rounded):
    """Slows the turning of the pairs that turn less than about once in the length the model first learned. Also returns the stretch.

    `rounded`: the ends of the change from full to slowed speed are whole pairs, as in llama.cpp. OpenAI's model has them exact ("truncate": false).
    """
    scale = lambda k: m("rope.scaling." + k)
    base, factor, learned = m("rope.freq_base"), scale("factor"), scale("original_context_length")
    turns = lambda n: (
        d * np.log(learned / (n * 2 * np.pi)) / (2 * np.log(base))
    )  # the pair that turns n times
    low, high = turns(scale("yarn_beta_fast")), turns(scale("yarn_beta_slow"))
    if rounded:
        low, high = np.floor(low), np.ceil(high)
    slowed = np.clip((np.arange(d // 2) - low) / (high - low), 0, 1)
    return rope_frequencies(base, d) * (1 - slowed + slowed / factor), 0.1 * np.log(factor) + 1


class Config:
    like_llama_cpp = False  # only to compare the two

    def __init__(self, f):
        m = self.m = lambda k: f.meta["gpt-oss." + k]
        assert f.meta["general.architecture"] == "gpt-oss"
        self.layers = m("block_count")
        self.dim = m("embedding_length")
        self.experts = m("expert_count")
        self.k = m("expert_used_count")
        self.ffn = m("expert_feed_forward_length")
        self.vocab = len(f.meta["tokenizer.ggml.tokens"])
        self.eps = m("attention.layer_norm_rms_epsilon")
        self.window = m("attention.sliding_window")
        self.near = [l % 2 == 0 for l in range(self.layers)]  # these see only the last `window` tokens
        self.heads = m("attention.head_count")
        self.kv_heads = [m("attention.head_count_kv")] * self.layers
        self.head_dim = [m("attention.key_length")] * self.layers
        self.freq, self.stretch = yarn_frequencies(m, self.head_dim[0], self.like_llama_cpp)


@F.functional
def attention(qkv: TensorValue, sinks: TensorValue, kv: BufferValue, start: TensorValue, l, c):
    """What the attention does between its two products."""
    n, h, g, d = qkv.shape[0], c.heads, c.kv_heads[l], c.head_dim[l]
    pos, start = positions(start, n)
    part = lambda a, heads: ops.reshape(qkv[:, a * d : (a + heads) * d], [n, heads, d])
    q, k = (rope(part(a, heads), pos, c.freq, c.stretch) for a, heads in ((0, h), (h, g)))
    store(kv, k, part(h + g, g).cast(BF), start)
    return ops.reshape(attend(q, kv, start, c.window if c.near[l] else 0, sinks=sinks), [n, h * d])


class OwnAttention(GptOssAttention):
    """Takes over a finished GptOssAttention and keeps only its sinks."""

    def replace(self, l, c):
        self.l, self.c = l, c
        self.qkv = Linear8(self.q_weight_dim + 2 * self.kv_weight_dim, c.dim, F32, bias=True)
        self.o_proj = Linear8(c.dim, self.q_weight_dim, F32, bias=True)
        del self.q_proj, self.k_proj, self.v_proj

    def forward(self, x, conversation, **_):
        kv = conversation.layers[self.l]
        return self.o_proj(attention(self.qkv(x), self.sinks, kv, conversation.start, self.l, self.c))


def max_config(c, max_len, mesh):
    """The sizes from the file under the names MAX's model reads."""
    scale = lambda k: c.m("rope.scaling." + k)
    # MAX wants its own memory of the conversation described too, which OwnAttention does not use
    memory = MHAKVCacheParams(
        dtype=BF, head_dim=c.head_dim[0], num_layers=1, devices=[GPU], n_kv_heads=c.kv_heads[0], page_size=128
    )
    return SimpleNamespace(
        devices=[GPU],
        dtype=BF,
        rope_scaling=YarnScalingParams(
            factor=scale("factor"),
            beta_fast=scale("yarn_beta_fast"),
            beta_slow=scale("yarn_beta_slow"),
            original_max_position_embeddings=scale("original_context_length"),
            truncate=False,
        ),
        hidden_size=c.dim,
        num_attention_heads=c.heads,
        num_key_value_heads=c.kv_heads[0],
        rope_theta=c.m("rope.freq_base"),
        max_position_embeddings=max_len,
        head_dim=c.head_dim[0],
        vocab_size=c.vocab,
        rms_norm_eps=c.eps,
        num_hidden_layers=c.layers,
        layer_types=[KINDS[s] for s in c.near[: c.layers]],
        sliding_window=c.window,
        attention_bias=True,
        num_local_experts=c.experts,
        num_experts_per_tok=c.k,
        intermediate_size=c.ffn,
        swiglu_limit=7.0,
        kv_params=MultiKVCacheParams.from_params({kind: memory for kind in KINDS.values()}),
        return_logits=ReturnLogits.LAST_TOKEN,
    )


def run(model, rows, conversation, offsets):
    return model(rows, conversation, conversation, None, offsets).next_token_logits


class GptOss(Borrowed):
    Config = Config
    slots = 24
    for_chat = {"slots": 23, "max_len": 4096}
    pack = staticmethod(pack_mx)

    def build(self):
        c, mesh, places = self.c, DeviceMesh((self.dev,), (1,), ("tp",)), {}
        with F.lazy(), default_dtype(F32), default_device(mesh):
            m = GptOssTextModel(max_config(c, self.max_len, mesh), mesh)
            m.embed_tokens, m.lm_head = Rows(), Linear8(c.vocab, c.dim, F32)
            for l, layer in enumerate(m.layers):
                layer.self_attn.__class__ = OwnAttention
                layer.self_attn.replace(l, c)
                layer.mlp = CachedExperts(layer.mlp, l, c, places, F32, CLAMPED, mx=True)
            return Whole(m, places, run)

    def weights(self):
        f = self.file
        out = {"model.norm.weight": f.floats("output_norm.weight")}
        stacked = lambda *names: np.concatenate([f.floats(n) for n in names], -1)

        def matrix(name, *files):
            parts = zip(*(split_8(np.array(f.raw(n)[0])) for n in files))
            out[name + ".weight"], out[name + ".scale"] = (np.concatenate(p) for p in parts)

        matrix("model.lm_head", "output.weight")
        for l in range(self.c.layers):
            name, blk = f"model.layers.{l}.", f"blk.{l}."
            out |= {name + k: f.floats(blk + n) for k, n in SMALL.items()}
            matrix(name + "self_attn.qkv", *(f"{blk}attn_{m}.weight" for m in "qkv"))
            matrix(name + "self_attn.o_proj", blk + "attn_output.weight")
            out[name + "self_attn.qkv.bias"] = stacked(*(f"{blk}attn_{m}.bias" for m in "qkv"))
            out[name + "mlp.gate_up_bias"] = stacked(*(f"{blk}ffn_{m}_exps.bias" for m in ("gate", "up")))
        return out

    def expert_files(self, l):
        name = "blk.{}.ffn_{}_exps.weight".format
        return [name(l, "gate"), name(l, "up")], [name(l, "down")]

    def look_up(self, ids):
        return unpack_8(self.words[np.array(ids)])
