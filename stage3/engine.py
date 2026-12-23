"""OLMoE on one GPU with an expert cache: all experts stay in pinned RAM, `slots` per layer live in VRAM.

With 8-bit weights (the default) all 64 of a layer fit, so they are loaded at the start and nothing is copied later.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "stage1"), str(ROOT / "stage2")]
from olmoe import *  # noqa: E402,F403
from max.driver import CPU  # noqa: E402
from cache import OVERFLOW, OWNER, TOTAL_MISS, TOTAL_NEED, WIDTH, pinned  # noqa: E402


F16, WEIGHT = DType.float16, {8: DType.int8, 16: BF}


def scale_shapes(c, bits): return [[c.experts, 2 * c.ffn], [c.experts, c.dim]] if bits == 8 else [[1, 1]] * 2      # 16 bits need no scales


def attend(q, kv, start):
    """Attention over the positions in use only, read straight from the cache."""
    return ops.inplace_custom("attention.step", device=GPU, values=[q, kv, start.cast(DType.uint32)], out_types=[TensorType(BF, q.shape, GPU)])[0].tensor


def linear_8(x, whole, scale):
    """`linear` with 8-bit weights and one scale for every 32 of them, for at most 8 tokens."""
    return ops.custom("expert_cache.linear", device=GPU, values=[x, whole, scale], out_types=[TensorType(BF, [x.shape[0], whole.shape[0]], GPU)])[0].tensor


def attention_8(x, w, kv, start, pos, c):
    """olmoe.attention with 8-bit weights. One product makes q, k and v."""
    n, d = x.shape[0], c.dim; split = lambda t: ops.reshape(t, [n, c.heads, c.head_dim]); qkv = linear_8(x, w["qkv"], w["qkv scale"])
    q, k = (rope(split(rms_norm(t, w[f"self_attn.{m}_norm"], c.eps)), pos, c) for t, m in ((qkv[:, :d], "q"), (qkv[:, d:2 * d], "k")))
    ops.buffer_store_slice(kv, ops.stack([k, split(qkv[:, 2 * d:])]), [slice(None), (slice(start, start + ops.shape_to_tensor([n])[0]), n)])
    return linear_8(ops.reshape(attend(q, kv, start), [n, d]), w["o"], w["o scale"])


def rest_types(c, rest):
    """A layer's weights except the experts, in graph input order: name -> (dtype, shape)."""
    if rest == 16: return {k: (BF, s) for k, s in layer_shapes(c).items()}
    kept = {k: (BF, s) for k, s in layer_shapes(c).items() if not k.endswith("proj")}; d = c.dim
    return kept | {"qkv": (DType.int8, [3 * d, d]), "qkv scale": (F16, [3 * d, d // 32]), "o": (DType.int8, [d, d]), "o scale": (F16, [d, d // 32])}


def moe_while_copying(x, weight, index, l, state, pools, hosts, scales, c, gelu=False):
    """`moe` for one layer that computes with the experts already in VRAM while the missing ones arrive."""
    cpu, slots = DeviceRef.CPU(), int(pools[0].shape[0]); u32 = lambda v: ops.constant(v, DType.uint32, device=cpu)
    slot = ops.inplace_custom("expert_cache.resolve", device=GPU, values=[index, state, u32(l), u32(c.experts), u32(slots)],
                              out_types=[TensorType(DType.int32, index.shape, GPU)])[0].tensor
    order, starts, restore, *_ = moe_create_indices(ops.reshape(slot, [-1]), slots)
    x = ops.gather(x, (order // c.k).cast(DType.int32), axis=0)
    y = ops.inplace_custom("expert_cache.moe", device=GPU, values=[x, starts, state, *pools, *hosts, *scales, u32(l)], parameters={"GELU": gelu},
                           out_types=[TensorType(BF, x.shape, GPU), TensorType(BF, [x.shape[0], 2 * c.ffn], GPU)])[0].tensor
    return moe_finalize(y, restore, weight, BF)


def to_8_bits(w, whole, scale):
    """Rounds bfloat16 rows (as uint16) to -127..127 in `whole`, with one scale per row, so that weight = whole * scale."""
    f = (w.astype(np.uint32) << 16).view(np.float32)
    scale[:] = np.maximum(np.abs(f).max(-1), 1e-12) / 127
    whole[:] = np.rint(f / scale[:, None])


def to_8_bits_fine(w):
    """The same with one float16 scale for every 32 weights: half the rounding error for 6% more bytes. Returns (whole, scale)."""
    f = (w.astype(np.uint32) << 16).view(np.float32).reshape(len(w), -1, 32)
    scale = (np.maximum(np.abs(f).max(-1), 1e-4) / 127).astype(np.float16)
    return np.clip(np.rint(f / scale[..., None].astype(np.float32)), -127, 127).astype(np.int8).reshape(w.shape), scale


def model_graph(c, slots, max_len, bits, rest):
    small = rest_types(c, rest); cpu = DeviceRef.CPU(); gu, dn = [2 * c.ffn, c.dim], [c.dim, c.ffn]; W = WEIGHT[bits]
    per_layer = [BufferType(BF, [2, max_len, c.heads, c.head_dim], GPU), BufferType(W, [slots, *gu], GPU), BufferType(W, [slots, *dn], GPU),
                 TensorType(W, [c.experts, *gu], cpu), TensorType(W, [c.experts, *dn], cpu),
                 *(TensorType(F32, s, GPU) for s in scale_shapes(c, bits)), *(TensorType(t, s, GPU) for t, s in small.values())]
    head = [TensorType(DType.int64, ["tokens"], GPU), TensorType(DType.int64, [], cpu), BufferType(DType.int32, [c.layers, WIDTH], GPU),
            TensorType(BF, [c.vocab, c.dim], GPU), TensorType(BF, [c.dim], GPU), TensorType(WEIGHT[rest], [c.vocab, c.dim], GPU), TensorType(F16, [c.vocab, c.dim // 32], GPU)]
    with Graph("olmoe_cached", input_types=head + per_layer * c.layers, custom_extensions=[ROOT / "stage1/kernels", ROOT / "stage3/kernels"]) as g:
        ids, start, state, embed, norm, lm, lm_scale = g.inputs[:7]
        start, n = start.tensor, ids.tensor.shape[0]
        pos = ops.range(0, ops.shape_to_tensor([n])[0], 1, out_dim=n, dtype=DType.int64, device=GPU) + start.to(GPU)
        x = ops.gather(embed.tensor, ids.tensor, axis=0)
        for l in range(c.layers):
            kv, pool_gu, pool_dn, host_gu, host_dn, scale_gu, scale_dn, *others = g.inputs[7 + l * len(per_layer):7 + (l + 1) * len(per_layer)]
            w = {k: v.tensor for k, v in zip(small, others)}
            y = rms_norm(x, w["input_layernorm"], c.eps)
            x = x + (attention_8(y, w, kv.buffer, start, pos, c) if rest == 8 else attention(y, w, kv.buffer, start, pos, max_len, c, attend))
            y = rms_norm(x, w["post_attention_layernorm"], c.eps)
            weight, index = route(y, w["mlp.gate"], c)
            x = x + moe_while_copying(y, weight, index, l, state.buffer, [pool_gu.buffer, pool_dn.buffer], [host_gu.tensor, host_dn.tensor], [scale_gu.tensor, scale_dn.tensor], c)
        x = rms_norm(x, norm.tensor, c.eps); logits = (linear_8(x, lm.tensor, lm_scale.tensor) if rest == 8 else linear(x, lm.tensor)).cast(F32)
        g.output(logits, ops.argmax(logits[-1, :], axis=-1))
    return g


class Engine(Runtime):
    def __init__(self, model, slots=None, max_len=512, log=print, layers=None, bits=8, rest=None):
        """`bits` is for the experts, `rest` for the attention and the last product (the same unless given)."""
        super().__init__(model); c, t = self.c, time.time(); c.layers = layers or c.layers
        rest = rest or bits; self.slots, self.max_len, self.bits = slots or (c.experts if bits == 8 else 37), max_len, bits
        self.chunk = min(self.slots // c.k, 8)                 # never more experts than slots, nor more rows per expert than expert_cache.moe takes
        self.model = self.load(model_graph(c, self.slots, max_len, bits, rest)); log(f"compiled in {time.time() - t:.0f}s"); t = time.time()
        state = np.zeros((c.layers, WIDTH), np.int32); full = self.slots == c.experts
        if full: state[:, OWNER:OWNER + c.experts] = np.arange(c.experts) + 1       # slot e holds expert e from the start
        self.state = Buffer.from_numpy(state).to(self.dev)
        self.inputs = [self.state, self.bf16(self.w["model.embed_tokens.weight"]), self.bf16(self.w["model.norm.weight"]), *self.product(["lm_head.weight"], rest)]; self.pools = []
        for l in range(c.layers):
            hosts, scales = self.experts(l)
            pool = [b.to(self.dev) if full else Buffer(b.dtype, [self.slots, *b.shape[1:]], device=self.dev) for b in hosts]
            self.inputs += [self.new_kv(max_len), *pool, *hosts, *(Buffer.from_numpy(s).to(self.dev) for s in scales), *self.others(l, rest)]; self.pools.append((pool, hosts))
        self.dev.synchronize(); log(f"weights loaded in {time.time() - t:.0f}s")

    def product(self, names, rest):
        """The named matrices, one above the other, and their scales (in 16 bits nothing reads them)."""
        w = np.concatenate([self.w[n] for n in names])
        if rest == 16: return self.bf16(w), Buffer.from_numpy(np.ones((len(w), w.shape[1] // 32), np.float16)).to(self.dev)
        return [Buffer.from_numpy(a).to(self.dev) for a in to_8_bits_fine(w)]

    def others(self, l, rest):
        if rest == 16: return self.small_weights(l)
        name = lambda n: f"model.layers.{l}.{n}.weight"
        return [*(self.bf16(self.w[name(n)]) for n in rest_types(self.c, 8) if n in layer_shapes(self.c)), *self.product([name(f"self_attn.{m}_proj") for m in "qkv"], 8), *self.product([name("self_attn.o_proj")], 8)]

    def experts(self, l):
        """Layer l's two expert matrices in pinned RAM, and their scales."""
        c = self.c; shapes = [c.experts, 2 * c.ffn, c.dim], [c.experts, c.dim, c.ffn]; scales = [np.ones(s, np.float32) for s in scale_shapes(c, self.bits)]
        if self.bits == 16:
            hosts = [pinned(self.dev, DType.uint16, s) for s in shapes]; self.w.experts(l, c, [h.to_numpy() for h in hosts])
            return [h.view(BF) for h in hosts], scales
        hosts = [pinned(self.dev, DType.int8, s) for s in shapes]; (gu, dn), (gs, ds) = [h.to_numpy() for h in hosts], scales; jobs = []
        with ThreadPoolExecutor(3) as work:                     # this thread reads the file in order while three others round
            for e in sorted(range(c.experts), key=str):
                for name, whole, scale in (("down", dn[e], ds[e]), ("gate", gu[e, :c.ffn], gs[e, :c.ffn]), ("up", gu[e, c.ffn:], gs[e, c.ffn:])):
                    jobs.append(work.submit(to_8_bits, np.array(self.w[f"model.layers.{l}.mlp.experts.{e}.{name}_proj.weight"]), whole, scale))
        for j in jobs: j.result()                              # raises if one failed
        return hosts, scales

    def step(self, ids, start):
        assert 0 < len(ids) <= self.chunk and start + len(ids) <= self.max_len
        return self.model.execute(Buffer.from_numpy(np.array(ids, np.int64)).to(self.dev), Buffer.from_numpy(np.array(start, np.int64)), *self.inputs)

    def prefill(self, ids, start=0):
        """Feeds the prompt in chunks; returns the last call's outputs and every row's logits."""
        rows = []
        for a in range(0, len(ids), self.chunk):
            logits, token = self.step(ids[a:a + self.chunk], start + a); rows.append(logits.to(CPU()).to_numpy())
        return token, np.concatenate(rows)

    def counters(self):
        s = self.state.to(CPU()).to_numpy(); return s[:, TOTAL_NEED].sum(), s[:, TOTAL_MISS].sum(), s[:, OVERFLOW].sum()
