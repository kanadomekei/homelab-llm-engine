"""Gemma 4 26B-A4B from a Q4_0 GGUF file: its sizes, its layers, and the engine that runs it. All large matrices stay in 4 bits."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

from engine.cache import WIDTH, pinned
from engine.engine import Engine
from engine.gguf import GGUF, pack, split, unpack
from engine.layers import BF, F32, GPU, KERNELS, attend, linear_4, moe_while_copying, positions, rms_norm, rope, rope_frequencies, store

U8 = DType.uint8
NORMS = {"attn_norm": "attn_norm.weight", "attn_post": "post_attention_norm.weight", "ffn_norm": "ffn_norm.weight", "ffn_post": "post_ffw_norm_1.weight",
         "moe_norm": "pre_ffw_norm_2.weight", "moe_post": "post_ffw_norm_2.weight", "both_post": "post_ffw_norm.weight", "route_scale": "ffn_gate_inp.scale"}


class Config:
    def __init__(self, f):
        m = lambda k: f.meta["gemma4." + k]; assert f.meta["general.architecture"] == "gemma4" and m("attention.shared_kv_layers") == 0 and m("embedding_length_per_layer_input") == 0
        self.dim, self.layers, self.heads, self.dense = m("embedding_length"), m("block_count"), m("attention.head_count"), m("feed_forward_length")
        self.experts, self.k, self.ffn = m("expert_count"), m("expert_used_count"), m("expert_feed_forward_length")
        self.eps, self.cap, self.vocab = m("attention.layer_norm_rms_epsilon"), m("final_logit_softcapping"), len(f.meta["tokenizer.ggml.tokens"])
        self.near, self.kv_heads = m("attention.sliding_window_pattern"), m("attention.head_count_kv")       # near: the layer sees only the last `window` tokens
        self.window = m("attention.sliding_window"); near, far = m("attention.key_length_swa"), m("attention.key_length")
        self.head_dim = [near if s else far for s in self.near]
        self.freq = {True: rope_frequencies(m("rope.freq_base_swa"), near), False: rope_frequencies(m("rope.freq_base"), far) / f.floats("rope_freqs.weight")}   # far: only the first quarter turns


def layer_types(c, l):
    """Layer l's weights except the experts, in graph input order: name -> (dtype, shape)."""
    q, kv = c.heads * c.head_dim[l], c.kv_heads[l] * c.head_dim[l]; low = lambda n, k: (U8, [n, k * 9 // 16])
    return {n: (F32, [c.dim]) for n in NORMS} | {"q_norm": (F32, [c.head_dim[l]]), "k_norm": (F32, [c.head_dim[l]]), "gate": (F32, [c.experts, c.dim]), "expert_scale": (F32, [c.experts]), "out_scale": (F32, [1]),
            "qkv": low(q + (2 if c.near[l] else 1) * kv, c.dim), "o": low(c.dim, q), "gate_up": low(2 * c.dense, c.dim), "down": low(c.dim, c.dense)}


def attention(x, w, kv, start, pos, c, l):
    """In the layers that see everything, the values are the keys before their norm."""
    n, h, d, near = x.shape[0], c.heads, c.head_dim[l], c.near[l]; g = c.kv_heads[l]; split_heads = lambda t, heads: ops.reshape(t, [n, heads, d]).cast(F32)
    qkv = linear_4(x, w["qkv"]); k = split_heads(qkv[:, h * d:(h + g) * d], g); v = split_heads(qkv[:, (h + g) * d:], g) if near else k
    q = rope(rms_norm(split_heads(qkv[:, :h * d], h), w["q_norm"], c.eps), pos, c.freq[near]); k = rope(rms_norm(k, w["k_norm"], c.eps), pos, c.freq[near])
    v = rms_norm(v, ops.constant(1.0, F32, device=GPU), c.eps).cast(BF)
    store(kv, k, v, start)
    return linear_4(ops.reshape(attend(q, kv, start, c.window if near else 0, scaled=False), [n, h * d]), w["o"])


def route(x, w, c):
    x = rms_norm(x, w["route_scale"], c.eps) * c.dim ** -0.5
    weight, index = ops.top_k(ops.softmax(x @ ops.transpose(w["gate"], 0, 1)), c.k); index = index.cast(DType.int32)
    return weight / ops.sum(weight, axis=-1) * ops.gather(w["expert_scale"], index, axis=0), index


def layer(x, w, kv, start, pos, l, state, pools, hosts, one, c):
    """`x` is float32 between the layers; each product takes bfloat16."""
    norm = lambda t, name: rms_norm(t.cast(F32), w[name], c.eps)
    x = x + norm(attention(norm(x, "attn_norm").cast(BF), w, kv, start, pos, c, l), "attn_post")
    a = linear_4(norm(x, "ffn_norm").cast(BF), w["gate_up"]).cast(F32)
    dense = linear_4((ops.gelu(a[:, :c.dense], approximate="tanh") * a[:, c.dense:]).cast(BF), w["down"])
    weight, index = route(x, w, c)
    experts = moe_while_copying(norm(x, "moe_norm").cast(BF), weight, index, l, state, pools, hosts, [one] * 2, c, gelu=True)
    return (x + norm(norm(dense, "ffn_post") + norm(experts, "moe_post"), "both_post")) * w["out_scale"]


def model_graph(c, slots, max_len, trace=False):
    """`trace` also returns what every layer hands on, for finding errors."""
    cpu = DeviceRef.CPU(); shapes = [2 * c.ffn, c.dim * 9 // 16], [c.dim, c.ffn * 9 // 16]; types = [layer_types(c, l) for l in range(c.layers)]
    per = [[BufferType(BF, [2, max_len, c.kv_heads[l], c.head_dim[l]], GPU), *(BufferType(U8, [slots, *s], GPU) for s in shapes), *(TensorType(U8, [c.experts, *s], cpu) for s in shapes),
            *(TensorType(t, s, GPU) for t, s in types[l].values())] for l in range(c.layers)]
    head = [TensorType(F32, ["tokens", c.dim], GPU), TensorType(DType.int64, [1], GPU), BufferType(DType.int32, [c.layers, WIDTH], GPU), TensorType(F32, [1, 1], GPU), TensorType(F32, [c.dim], GPU), TensorType(U8, [c.vocab, c.dim * 9 // 16], GPU)]
    with Graph("gemma4", input_types=head + sum(per, []), custom_extensions=KERNELS) as g:
        x, start, state, one, norm, words = g.inputs[:6]; x, seen, at = x.tensor, [], 6; pos, start = positions(start.tensor, x.shape[0])
        for l in range(c.layers):
            kv, pa, pb, ha, hb, *others = g.inputs[at:at + len(per[l])]; at += len(per[l])
            x = layer(x, {k: v.tensor for k, v in zip(types[l], others)}, kv.buffer, start, pos, l, state.buffer, [pa.buffer, pb.buffer], [ha.tensor, hb.tensor], one.tensor, c); seen.append(x)
        logits = ops.tanh(linear_4(rms_norm(x[-1:, :], norm.tensor, c.eps).cast(BF), words.tensor).cast(F32) / c.cap) * c.cap
        g.output(logits, ops.argmax(logits[-1, :], axis=-1), *([ops.stack(seen)] if trace else []))
    return g


class Gemma4(Engine):
    def __init__(self, path, slots=76, max_len=2048, log=print, layers=None, trace=False, chunk=512):
        self.file = f = GGUF(path); self.c = c = Config(f); c.layers = layers or c.layers; self.dev = Accelerator(); self.session = InferenceSession(devices=[self.dev]); t = time.time()
        self.slots, self.max_len, self.chunk = slots, max_len, chunk; put = lambda a: Buffer.from_numpy(np.ascontiguousarray(a)).to(self.dev)
        self.model = self.load(model_graph(c, slots, max_len, trace)); log(f"compiled in {time.time() - t:.0f}s"); t = time.time()
        low = lambda *names: put(pack(np.concatenate([np.array(f.raw(n)[0]) for n in names]))); self.words = np.array(f.raw("token_embd.weight")[0])    # in RAM, not read from the disk word by word. It also makes the last product
        self.state = put(np.zeros((c.layers, WIDTH), np.int32)); self.inputs = [self.state, put(np.ones((1, 1), np.float32)), put(f.floats("output_norm.weight")), low("token_embd.weight")]; self.pools = []
        with ThreadPoolExecutor(3) as work:
            for l in range(c.layers):
                b = f"blk.{l}."; hosts = []
                for name in ("gate_up", "down"):
                    raw = f.raw(f"{b}ffn_{name}_exps.weight")[0]; host = pinned(self.dev, U8, list(raw.shape)); into = host.to_numpy(); hosts.append(host)
                    list(work.map(lambda e: pack(np.array(raw[e]), into[e]), range(c.experts)))
                pool = [Buffer(U8, [slots, *h.shape[1:]], device=self.dev) for h in hosts]; self.pools.append((pool, hosts))
                small = {**{k: b + n for k, n in NORMS.items()}, "q_norm": b + "attn_q_norm.weight", "k_norm": b + "attn_k_norm.weight", "gate": b + "ffn_gate_inp.weight", "expert_scale": b + "ffn_down_exps.scale", "out_scale": b + "layer_output_scale.weight"}
                kv = put(np.zeros((2, max_len, c.kv_heads[l], c.head_dim[l]), np.uint16)).view(BF)
                self.inputs += [kv, *pool, *hosts, *(put(f.floats(n)) for n in small.values()), low(*(f"{b}attn_{m}.weight" for m in ("qkv" if c.near[l] else "qk"))), low(b + "attn_output.weight"), low(b + "ffn_gate.weight", b + "ffn_up.weight"), low(b + "ffn_down.weight")]
        self.dev.synchronize(); log(f"weights loaded in {time.time() - t:.0f}s")

    def feed(self, ids):
        """The words' rows of the table, unpacked on the CPU: a few kilobytes, so the table need not be in VRAM twice."""
        return Buffer.from_numpy(unpack(*split(np.array(self.words[np.array(ids)]))) * np.float32(self.c.dim ** 0.5))
