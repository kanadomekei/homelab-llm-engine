"""OLMoE on one GPU with an expert cache: all experts stay in pinned RAM, `slots` per layer live in VRAM."""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "stage1"), str(ROOT / "stage2")]
from olmoe import *  # noqa: E402,F403
from max.driver import CPU  # noqa: E402
from cache import OVERFLOW, TOTAL_MISS, TOTAL_NEED, WIDTH, pinned  # noqa: E402


def moe_while_copying(x, weight, index, l, state, pools, hosts, c):
    """`moe` for one layer that computes with the experts already in VRAM while the missing ones arrive."""
    cpu, slots = DeviceRef.CPU(), int(pools[0].shape[0]); u32 = lambda v: ops.constant(v, DType.uint32, device=cpu)
    slot = ops.inplace_custom("expert_cache.resolve", device=GPU, values=[index, state, u32(l), u32(c.experts), u32(slots)],
                              out_types=[TensorType(DType.int32, index.shape, GPU)])[0].tensor
    order, starts, restore, *_ = moe_create_indices(ops.reshape(slot, [-1]), slots)
    x = ops.gather(x, (order // c.k).cast(DType.int32), axis=0)
    y = ops.inplace_custom("expert_cache.moe", device=GPU, values=[x, starts, state, *pools, *hosts, u32(l)],
                           out_types=[TensorType(BF, x.shape, GPU), TensorType(BF, [x.shape[0], 2 * c.ffn], GPU)])[0].tensor
    return moe_finalize(y, restore, weight, BF)


def model_graph(c, slots, max_len):
    shapes = layer_shapes(c); cpu = DeviceRef.CPU(); gu, dn = [2 * c.ffn, c.dim], [c.dim, c.ffn]
    per_layer = [BufferType(BF, [2, max_len, c.heads, c.head_dim], GPU), BufferType(BF, [slots, *gu], GPU), BufferType(BF, [slots, *dn], GPU),
                 TensorType(BF, [c.experts, *gu], cpu), TensorType(BF, [c.experts, *dn], cpu), *(TensorType(BF, s, GPU) for s in shapes.values())]
    head = [TensorType(DType.int64, ["tokens"], GPU), TensorType(DType.int64, [], cpu), BufferType(DType.int32, [c.layers, WIDTH], GPU),
            TensorType(BF, [c.vocab, c.dim], GPU), TensorType(BF, [c.dim], GPU), TensorType(BF, [c.vocab, c.dim], GPU)]
    with Graph("olmoe_cached", input_types=head + per_layer * c.layers, custom_extensions=[ROOT / "stage1/kernels"]) as g:
        ids, start, state, embed, norm, lm = g.inputs[:6]
        start, n = start.tensor, ids.tensor.shape[0]
        pos = ops.range(0, ops.shape_to_tensor([n])[0], 1, out_dim=n, dtype=DType.int64, device=GPU) + start.to(GPU)
        x = ops.gather(embed.tensor, ids.tensor, axis=0)
        for l in range(c.layers):
            kv, pool_gu, pool_dn, host_gu, host_dn, *rest = g.inputs[6 + l * len(per_layer):6 + (l + 1) * len(per_layer)]
            w = {k: v.tensor for k, v in zip(shapes, rest)}
            x = x + attention(rms_norm(x, w["input_layernorm"], c.eps), w, kv.buffer, start, pos, max_len, c)
            y = rms_norm(x, w["post_attention_layernorm"], c.eps)
            weight, index = route(y, w["mlp.gate"], c)
            x = x + moe_while_copying(y, weight, index, l, state.buffer, [pool_gu.buffer, pool_dn.buffer], [host_gu.tensor, host_dn.tensor], c)
        logits = linear(rms_norm(x, norm.tensor, c.eps), lm.tensor).cast(F32)
        g.output(logits, ops.argmax(logits[-1, :], axis=-1))
    return g


class Engine(Runtime):
    def __init__(self, model, slots=37, max_len=512, log=print, layers=None):
        super().__init__(model); c, t = self.c, time.time(); c.layers = layers or c.layers; self.slots, self.max_len = slots, max_len
        self.chunk = slots // c.k                              # this many tokens can never need more experts than slots
        assert self.chunk <= 8                                 # the most rows per expert that expert_cache.moe takes
        self.model = self.load(model_graph(c, slots, max_len)); log(f"compiled in {time.time() - t:.0f}s"); t = time.time()
        self.state = Buffer.from_numpy(np.zeros((c.layers, WIDTH), np.int32)).to(self.dev)
        self.inputs = [self.state, *(self.bf16(self.w[n]) for n in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"))]
        for l in range(c.layers):
            gu, dn = pinned(self.dev, DType.uint16, [c.experts, 2 * c.ffn, c.dim]), pinned(self.dev, DType.uint16, [c.experts, c.dim, c.ffn])
            self.w.experts(l, c, (gu.to_numpy(), dn.to_numpy()))
            pool = [Buffer(BF, [slots, *b.shape[1:]], device=self.dev) for b in (gu, dn)]
            self.inputs += [self.new_kv(max_len), *pool, gu.view(BF), dn.view(BF), *self.small_weights(l)]
        self.dev.synchronize(); log(f"weights loaded in {time.time() - t:.0f}s")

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
