"""OLMoE on one GPU with an expert cache: all experts stay in pinned RAM, `slots` per layer live in VRAM.

With 8-bit weights (the default) all 64 of a layer fit, so they are loaded at the start and nothing is copied later.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from max.driver import CPU, Accelerator, Buffer
from max.engine import InferenceSession

from engine.cache import *  # noqa: F403
from engine.layers import *  # noqa: F403
from engine.models.olmoe import *  # noqa: F403
from engine.weights import *  # noqa: F403


class Runtime:
    def __init__(self, model):
        self.c, self.w, self.dev = Config(model), Weights(model), Accelerator()
        self.session = InferenceSession(devices=[self.dev])

    def load(self, graph): return self.session.init(self.session.compile(graph))
    def bf16(self, a): return Buffer.from_numpy(np.ascontiguousarray(a)).view(BF).to(self.dev)
    def small_weights(self, i): return [self.bf16(self.w[f"model.layers.{i}.{n}.weight"]) for n in layer_shapes(self.c)]

    def new_kv(self, max_len):
        """Must start at zero: attention gives unused rows weight 0, but 0 * NaN from stale memory is still NaN."""
        return self.bf16(np.zeros((2, max_len, self.c.heads, self.c.head_dim), np.uint16))


class Engine(Runtime):
    def __init__(self, model, slots=None, max_len=512, log=print, layers=None, bits=8, rest=None):
        """`bits` is for the experts, `rest` for the attention and the last product (the same unless given)."""
        super().__init__(model); c, t = self.c, time.time(); c.layers = layers or c.layers
        rest = rest or bits; self.slots, self.max_len, self.bits = slots or (c.experts if bits == 8 else 37), max_len, bits
        self.chunk = 64                                        # tokens read at once; the graph returns every one's logits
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

    recorded = None                                            # the buffers of the recorded step, once there is one
    replays = True                                             # False: always hand the GPU its work anew

    def feed(self, ids):
        """The new tokens as the graph's first input, in RAM."""
        return Buffer.from_numpy(np.array(ids, np.int64))

    def step(self, ids, start):
        """Returns the logits and the likeliest next token. Read them before the next call: single tokens always use the same buffers.

        MAX hands the GPU over a thousand pieces of work a token. For single tokens that is recorded once and then replayed in one go.
        A replay repeats whatever the CPU decided, so all that changes (the token, the position, the cache's state) must be in GPU memory.
        """
        assert 0 < len(ids) <= self.chunk and start + len(ids) <= self.max_len
        new = self.feed(ids), Buffer.from_numpy(np.array([start], np.int64))
        if len(ids) > 1 or not self.replays: return self.model.execute(*(b.to(self.dev) for b in new), *self.inputs)
        if self.recorded: [old.inplace_copy_from(b) for old, b in zip(self.recorded[0], new)]
        else: mine = [b.to(self.dev) for b in new]; self.recorded = mine, self.model.capture(1, *mine, *self.inputs)
        self.model.replay(1, *self.recorded[0], *self.inputs); return self.recorded[1]

    def prefill(self, ids, start=0):
        """Feeds the prompt in chunks; returns the last call's outputs and every row's logits."""
        rows = []
        for a in range(0, len(ids), self.chunk):
            logits, token = self.step(ids[a:a + self.chunk], start + a); rows.append(logits.to(CPU()).to_numpy())
        return token, np.concatenate(rows)

    def counters(self):
        s = self.state.to(CPU()).to_numpy(); return s[:, TOTAL_NEED].sum(), s[:, TOTAL_MISS].sum(), s[:, OVERFLOW].sum()
