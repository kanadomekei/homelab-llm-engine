"""Gemma 4 as MAX's own model library defines it, with two of its parts replaced: the experts (by our cache) and the large matrices (by our 4-bit product).

The layers, norms, router, rotary embedding, attention and the memory of the conversation are MAX's (Apache 2.0, max.pipelines.architectures.gemma4_modulev3).
With own_attention (the default) the attention and the memory it reads are ours too. Same interface as engine.models.gemma4.Gemma4, so the same tests run on both.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from max import functional as F
from max import tree
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, BufferValue, DeviceRef, TensorType, TensorValue, ops
from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues, kv_input_values
from max.nn.kv_cache import MultiKVCacheParams
from max.nn.kv_cache.cache_params import BatchCharacteristics, KVCacheAssignments, MHAKVCacheParams
from max.nn.outputs import ReturnHiddenStates, ReturnLogits
from max.pipelines.architectures.gemma4_modulev3.gemma4 import Gemma4TextModel
from max.pipelines.architectures.gemma4_modulev3.layers.attention import Gemma4Attention
from max.pipelines.architectures.gemma4_modulev3.layers.rotary_embedding import ProportionalScalingParams
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import DeviceMapping, DeviceMesh

from engine.cache import WIDTH, pinned
from engine.gguf import GGUF, pack
from engine.layers import BF, F32, GPU, KERNELS, attend, linear_4, moe_while_copying, positions, rms_norm, rope, store
from engine.models.gemma4 import Config, Gemma4

U8, U32 = DType.uint8, DType.uint32; PAGE = 128
# MAX's name of a layer's small weight -> the file's
SMALL = {"input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "post_attention_norm.weight", "pre_feedforward_layernorm.weight": "ffn_norm.weight",
         "post_feedforward_layernorm_1.weight": "post_ffw_norm_1.weight", "moe_block.pre_expert_norm.weight": "pre_ffw_norm_2.weight", "post_feedforward_layernorm_2.weight": "post_ffw_norm_2.weight",
         "post_feedforward_layernorm.weight": "post_ffw_norm.weight", "moe_block.gate.scale": "ffn_gate_inp.scale", "moe_block.gate.gate_score.weight": "ffn_gate_inp.weight",
         "moe_block.gate.per_expert_scale": "ffn_down_exps.scale", "layer_scalar": "layer_output_scale.weight", "self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight"}


@F.functional
def product(x: TensorValue, packed: TensorValue): return linear_4(x, packed)


@F.functional
def cached_experts(x: TensorValue, weight: TensorValue, index: TensorValue, state: BufferValue, a: BufferValue, b: BufferValue, host_a: TensorValue, host_b: TensorValue, one: TensorValue, l, c):
    return moe_while_copying(x, weight.cast(F32), index.cast(DType.int32), l, state, [a, b], [host_a, host_b], [one] * 2, c, gelu=True)


@F.functional
def cached_attention(qkv: TensorValue, q_norm: TensorValue, k_norm: TensorValue, kv: BufferValue, start: TensorValue, l, c):
    """What engine.models.gemma4.attention does between its two products."""
    n, h, d, near = qkv.shape[0], c.heads, c.head_dim[l], c.near[l]; g = c.kv_heads[l]; heads = lambda a, m: ops.reshape(qkv[:, a * d:(a + m) * d], [n, m, d]).cast(F32)
    pos, start = positions(start, n); k = heads(h, g); v = rms_norm(heads(h + g, g) if near else k, ops.constant(1.0, F32, device=GPU), c.eps).cast(BF)
    q, k = (rope(rms_norm(t, w.cast(F32), c.eps), pos, c.freq[near]) for t, w in ((heads(0, h), q_norm), (k, k_norm)))
    store(kv, k, v, start); return ops.reshape(attend(q, kv, start, c.window if near else 0, scaled=False), [n, h * d])


class Linear4(Module):
    """Replaces a Linear: the weight stays in 4 bits."""
    def __init__(self, rows, columns): super().__init__(); self.weight = Tensor.zeros([rows, columns * 9 // 16], dtype=U8)
    def forward(self, x): return product(x, self.weight)


class Dense4(Module):
    """Replaces MLP."""
    def __init__(self, old, dim, ffn): super().__init__(); self.gate_up, self.down, self.act = Linear4(2 * ffn, dim), Linear4(dim, ffn), old.activation_function
    def forward(self, x):
        gate, up = self.gate_up(x).split([self.gate_up.weight.shape[0] // 2] * 2, axis=-1); return self.down(self.act(gate) * up)


class Own:
    def __init__(self, layers, start): self.layers, self.start = layers, start


class Attention4(Gemma4Attention):
    """MAX's attention; only the matrices are ours."""
    def replace(self, l, c):
        dim, self.l, self.c = c.dim, l, c; kv = self.kv_weight_dim * (2 if self._has_v_proj else 1); self.qkv, self.o_proj = Linear4(self.q_weight_dim + kv, dim), Linear4(dim, self.q_weight_dim); del self.q_proj, self.k_proj
        if self._has_v_proj: del self.v_proj

    def forward(self, x, kv, *, input_row_offsets):
        """With our attention, `kv` is every layer's memory and where the new tokens start."""
        if not isinstance(kv, Own): return super().forward(x, kv, input_row_offsets=input_row_offsets)
        return self.o_proj(cached_attention(self.qkv(x), self.q_norm.weight, self.k_norm.weight, kv.layers[self.l], kv.start, self.l, self.c))

    def _project_qkv(self, x):
        parts = self.qkv(x).split([self.q_weight_dim] + [self.kv_weight_dim] * (2 if self._has_v_proj else 1), axis=-1); return parts[0], parts[1], parts[-1]


class Experts(Module):
    """Replaces Gemma4MoE: its router and norm, our cache. `at` is filled while the graph is built."""
    def __init__(self, old, l, c, at): super().__init__(); self.gate, self.pre_expert_norm = old.gate, old.pre_expert_norm; self.where = lambda: at[l]; self.l, self.c = l, c
    def forward(self, x):
        index, weight = self.gate(x); return cached_experts(self.pre_expert_norm(x), weight, index, *self.where(), self.l, self.c)


def rounded_bf16(a):
    """float32 as bfloat16, to the nearest (ties to even)."""
    b = np.ascontiguousarray(a, np.float32).view(np.uint32); return Buffer.from_numpy(((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)).view(BF, a.shape)


class Rows(Module):
    """Replaces the word table: the CPU has looked the words up already."""
    def forward(self, x): return x


class Whole(Module):
    def __init__(self, model, kv, mesh, at): super().__init__(); self.model = model; self.kv = lambda: (kv, mesh, at)
    def forward(self, rows, offsets, *rest):
        kv, mesh, at = self.kv(); count = len(self.model.layers)
        if kv is None: start, layers, rest = rest[0], rest[1:1 + count], rest[1 + count:]; caches = [Own(layers, start)] * 2
        else: n = len(kv.flattened_kv_inputs()); caches = [PagedCacheValues.from_upstream(k, DeviceMapping.replicated(mesh)) for k in kv.unflatten_basic_kv_tree(iter(kv_input_values(rest[:n])))]; rest = rest[n:]
        state, one, *rest = rest
        for l in range(count): a, b, host_a, host_b = rest[4 * l:4 * l + 4]; at[l] = state, a, b, host_a, host_b, one
        logits, = self.model(rows.cast(BF), *caches, None, offsets, None, None)
        return logits, F.argmax(logits, axis=-1).reshape([1])


def max_model(c, max_len, mesh, own_attention):
    """MAX's model with the parts replaced, and the shape of its conversation memory."""
    leaf = lambda near: MHAKVCacheParams(dtype=BF, head_dim=next(d for d, s in zip(c.head_dim, c.near) if s == near), num_layers=sum(s == near for s in c.near[:c.layers]), devices=[GPU],
                                         n_kv_heads=next(k for k, s in zip(c.kv_heads, c.near) if s == near), page_size=PAGE, window_size=c.window if near else None)
    kv = MultiKVCacheParams.from_params({"sliding_attention": leaf(True), "full_attention": leaf(False)}); at = {}
    text = SimpleNamespace(quant_config=None, hidden_size=c.dim, num_attention_heads=c.heads, sliding_window_rope_theta=c.theta[True], global_rope_theta=c.theta[False], max_position_embeddings=max_len,
                           head_dim=kv.children["sliding_attention"].head_dim, global_head_dim=kv.children["full_attention"].head_dim, global_rope_scaling=ProportionalScalingParams(0.25), vocab_size=c.vocab,
                           rms_norm_eps=c.eps, final_logit_softcapping=c.cap, num_hidden_layers=c.layers, layer_types=["sliding_attention" if s else "full_attention" for s in c.near[:c.layers]],
                           enable_moe_block=True, num_experts=c.experts, top_k_experts=c.k, moe_intermediate_size=c.ffn, hidden_activation="gelu_tanh", intermediate_size=c.dense,
                           num_key_value_heads=c.kv_heads[c.near.index(True)], num_global_key_value_heads=c.kv_heads[c.near.index(False)], attention_k_eq_v=True, sliding_window=c.window,
                           return_logits=ReturnLogits.LAST_TOKEN, return_hidden_states=ReturnHiddenStates.NONE)
    with F.lazy(), default_dtype(BF), default_device(mesh):
        m = Gemma4TextModel(SimpleNamespace(text_config=text, dtype=BF, unquantized_dtype=BF, tie_word_embeddings=False, kv_params=kv), mesh)
        m.embed_tokens, m.lm_head = Rows(), Linear4(c.vocab, c.dim)
        for l, layer in enumerate(m.layers):
            layer.self_attn.__class__ = Attention4; layer.self_attn.replace(l, c); layer.mlp = Dense4(layer.mlp, c.dim, c.dense); layer.moe_block = Experts(layer.moe_block, l, c, at)
        return Whole(m, None if own_attention else kv, mesh, at), kv


class Gemma4Max(Gemma4):
    def __init__(self, path, slots=76, max_len=2048, log=print, layers=None, chunk=512, own_attention=os.environ.get("ATTENTION") != "max"):
        self.file = f = GGUF(path); self.c = c = Config(f); c.layers = layers or c.layers; c.theta = {True: f.meta["gemma4.rope.freq_base_swa"], False: f.meta["gemma4.rope.freq_base"]}
        self.dev = Accelerator(); self.session = InferenceSession(devices=[self.dev]); self.slots, self.max_len, self.chunk = slots, max_len, chunk; put = lambda a: Buffer.from_numpy(np.ascontiguousarray(a)).to(self.dev); t = time.time()
        whole, self.kv = max_model(c, max_len, DeviceMesh((self.dev,), (1,), ("tp",)), own_attention); self.own = own_attention; low = lambda *names: pack(np.concatenate([np.array(f.raw(n)[0]) for n in names])); self.words = np.array(f.raw("token_embd.weight")[0])
        weights = {"model.norm.weight": f.floats("output_norm.weight"), "model.lm_head.weight": low("token_embd.weight")}
        for l in range(c.layers):
            b, m = f"blk.{l}.", f"model.layers.{l}."; weights |= {m + k: f.floats(b + n) for k, n in SMALL.items()}
            weights |= {m + "self_attn.qkv.weight": low(*(f"{b}attn_{x}.weight" for x in ("qkv" if c.near[l] else "qk"))), m + "self_attn.o_proj.weight": low(b + "attn_output.weight"),
                        m + "mlp.gate_up.weight": low(b + "ffn_gate.weight", b + "ffn_up.weight"), m + "mlp.down.weight": low(b + "ffn_down.weight")}
        missing = {n for n, _ in whole.parameters} ^ set(weights); assert not missing, sorted(missing)[:20]
        shapes = [2 * c.ffn, c.dim * 9 // 16], [c.dim, c.ffn * 9 // 16]
        types = [TensorType(F32, ["tokens", c.dim], GPU), TensorType(U32, [2], GPU), *([TensorType(DType.int64, [1], GPU), *(BufferType(BF, [2, max_len, c.kv_heads[l], c.head_dim[l]], GPU) for l in range(c.layers))] if self.own else self.kv.flattened_kv_inputs()), BufferType(DType.int32, [c.layers, WIDTH], GPU), TensorType(F32, [1, 1], GPU)]
        for _ in range(c.layers): types += [*(BufferType(U8, [slots, *s], GPU) for s in shapes), *(TensorType(U8, [c.experts, *s], DeviceRef.CPU()) for s in shapes)]
        self.model = whole.compile(*types, weights={k: rounded_bf16(v) if v.dtype == np.float32 else Buffer.from_numpy(v) for k, v in weights.items()}, session=self.session, custom_extensions=KERNELS).engine_model
        del weights; log(f"compiled in {time.time() - t:.0f}s"); t = time.time()
        self.state = put(np.zeros((c.layers, WIDTH), np.int32)); self.inputs = [self.state, put(np.ones((1, 1), np.float32))]; self.pools = []
        with ThreadPoolExecutor(3) as work:
            for l in range(c.layers):
                hosts = []
                for name in ("gate_up", "down"):
                    raw = f.raw(f"blk.{l}.ffn_{name}_exps.weight")[0]; host = pinned(self.dev, U8, list(raw.shape)); into = host.to_numpy(); hosts.append(host); list(work.map(lambda e: pack(np.array(raw[e]), into[e]), range(c.experts)))
                pool = [Buffer(U8, [slots, *h.shape[1:]], device=self.dev) for h in hosts]; self.pools.append((pool, hosts)); self.inputs += [*pool, *hosts]
        if self.own: self.inputs = [*(Buffer.zeros([2, max_len, c.kv_heads[l], c.head_dim[l]], BF, self.dev) for l in range(c.layers)), *self.inputs]
        else: self.pages = {k: p.allocate_buffers(max_len // PAGE)[0] for k, p in self.kv.children.items()}; self.table = put(np.arange(max_len // PAGE, dtype=np.uint32)[None])
        self.records = {}
        self.dev.synchronize(); log(f"weights loaded in {time.time() - t:.0f}s")

    def memory(self, start, n, bound):
        """What MAX's attention reads: `start` tokens are remembered, `n` are new; `bound` is the most the recorded work must allow for."""
        length = Buffer.from_numpy(np.array([start], np.uint32)).to(self.dev); one = lambda v: Buffer.from_numpy(np.array(v, np.uint32))
        a = lambda b: KVCacheAssignments([length], [{b.leaf_id: self.table}], one([n]), one([bound]), BatchCharacteristics(1, n, bound), one([0] * 7))
        return length, tree.leaves([p.build_runtime_inputs([a(self.pages[k])], [self.pages[k]]) for k, p in self.kv.children.items()])    # a list: a dictionary's leaves come in another order

    def step(self, ids, start):
        """Our attention reads the position in GPU memory, so one recording fits every length. MAX's work depends on the length, so it is recorded again every 256 tokens."""
        n = len(ids); assert 0 < n <= self.chunk and start + n <= self.max_len; to = lambda a, t: Buffer.from_numpy(np.array(a, t)).to(self.dev); rows = self.feed(ids)
        if n > 1 or not self.replays: return self.model.execute(rows.to(self.dev), to([0, n], np.uint32), *([to([start], np.int64)] if self.own else self.memory(start, n, start + n)[1]), *self.inputs)
        bound = self.max_len if self.own else min(self.max_len, -(-(start + 1) // 256) * 256); at = Buffer.from_numpy(np.array([start], np.int64 if self.own else np.uint32))
        if bound in self.records: (mine, length), _ = self.records[bound]; mine[0].inplace_copy_from(rows); length.inplace_copy_from(at)
        else:
            length, kv = (lambda b: (b, [b]))(at.to(self.dev)) if self.own else self.memory(start, 1, bound)
            mine = [rows.to(self.dev), to([0, 1], np.uint32), *kv]; self.records[bound] = (mine, length), self.model.capture(bound, *mine, *self.inputs)
        self.model.replay(bound, *mine, *self.inputs); return self.records[bound][1]
