"""Checks the attention kernel and 8-bit product against NumPy, then times 16 layers of attention built in three ways.

Random weights, one layer's worth shared by all layers: about 100 MB of VRAM plus the caches. Usage: attention.py MODEL [rounds]
"""
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
from engine.engine import *  # noqa: E402,F403

r = object.__new__(Runtime); r.c, r.dev = Config(sys.argv[1]), Accelerator(); r.session = InferenceSession(devices=[r.dev]); c = r.c; cpu = DeviceRef.CPU(); L = 512
EXT = KERNELS; rng = np.random.default_rng(0); say = lambda *a: print(*a, flush=True)
bf = lambda a: (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16); f32 = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
kv_type, i64 = BufferType(BF, [2, L, c.heads, c.head_dim], GPU), TensorType(DType.int64, [], cpu)
with Graph("attend", custom_extensions=EXT, input_types=[TensorType(BF, ["tokens", c.heads, c.head_dim], GPU), kv_type, i64]) as g: g.output(attend(g.inputs[0].tensor, g.inputs[1].buffer, g.inputs[2].tensor))
m = r.load(g); worst = 0
for start, n in ((0, 1), (0, 8), (5, 1), (63, 1), (64, 3), (255, 2), (300, 8), (504, 8), (511, 1), (0, 300), (250, 13)):
    q, kv = bf(rng.standard_normal((n, c.heads, c.head_dim)) * 1.5), bf(rng.standard_normal((2, L, c.heads, c.head_dim))); kv[:, start + n:] = 0x7FC0      # NaN after the last position: reading it would show
    got = f32(m.execute(r.bf16(q), r.bf16(kv), Buffer.from_numpy(np.array(start, np.int64)))[0].view(DType.uint16).to(CPU()).to_numpy()); Q, K, V = f32(q).astype(np.float64), *f32(kv).astype(np.float64); want = np.zeros(got.shape)
    for t in range(n):
        s = np.einsum("hd,phd->hp", Q[t], K[:start + t + 1]) / c.head_dim ** 0.5; s = np.exp(s - s.max(1, keepdims=True)); want[t] = np.einsum("hp,phd->hd", s / s.sum(1, keepdims=True), V[:start + t + 1])
    err = np.linalg.norm(got - want) / np.linalg.norm(want); worst = max(worst, err); assert err < 4e-3, (start, n, err)
say(f"right for 11 cases, largest error {worst:.2%} (bf16 itself rounds by up to 0.4%)")

worst = 0
for heads, shared, d, window in ((16, 8, 256, 1024), (16, 2, 512, 0)):      # Gemma 4's two kinds: neighbouring heads share keys, no scaling, one sees only a window
    with Graph("attend_shared", custom_extensions=EXT, input_types=[TensorType(BF, ["tokens", heads, d], GPU), BufferType(BF, [2, 2048, shared, d], GPU), i64]) as g: g.output(attend(g.inputs[0].tensor, g.inputs[1].buffer, g.inputs[2].tensor, window, scaled=False))
    m = r.load(g)
    for start, n in ((0, 1), (3, 8), (1019, 8), (1024, 1), (1500, 3), (2040, 8), (0, 600), (900, 300)):
        q, kv = bf(rng.standard_normal((n, heads, d)) * 0.1), bf(rng.standard_normal((2, 2048, shared, d))); kv[:, start + n:] = 0x7FC0
        if window: kv[:, :max(0, start + 1 - window)] = 0x7FC0                                    # NaN before the first token's window too
        got = f32(m.execute(r.bf16(q), r.bf16(kv), Buffer.from_numpy(np.array(start, np.int64)))[0].view(DType.uint16).to(CPU()).to_numpy()); Q = f32(q).astype(np.float64); K, V = np.repeat(f32(kv).astype(np.float64), heads // shared, 2); want = np.zeros(got.shape)
        for t in range(n):
            end = start + t + 1; seen = slice(max(0, end - window) if window else 0, end); s = np.einsum("hd,phd->hp", Q[t], K[seen]); s = np.exp(s - s.max(1, keepdims=True)); want[t] = np.einsum("hp,phd->hd", s / s.sum(1, keepdims=True), V[seen])
        err = np.linalg.norm(got - want) / np.linalg.norm(want); worst = max(worst, err); assert err < 4e-3, (heads, shared, d, window, start, n, err)
say(f"right for 16 cases with shared keys and a window, largest error {worst:.2%}")

for out, n in ((c.dim, 1), (3 * c.dim, 8), (4096, 3), (4096, 21)):
    w, x = rng.integers(-127, 128, (out, c.dim), np.int8), bf(rng.standard_normal((n, c.dim))); scale = rng.uniform(1e-4, 3e-4, (out, c.dim // 32)).astype(np.float16)
    with Graph("linear_8", custom_extensions=EXT, input_types=[TensorType(BF, x.shape, GPU), TensorType(DType.int8, w.shape, GPU), TensorType(F16, scale.shape, GPU)]) as g: g.output(linear_8(*(t.tensor for t in g.inputs)))
    got = f32(r.load(g).execute(r.bf16(x), Buffer.from_numpy(w).to(r.dev), Buffer.from_numpy(scale).to(r.dev))[0].view(DType.uint16).to(CPU()).to_numpy()); want = f32(x).astype(np.float64) @ (w * np.repeat(scale.astype(np.float64), 32, 1)).T
    err = np.linalg.norm(got - want) / np.linalg.norm(want); assert err < 4e-3, (out, n, err)
say("8-bit product right for 4 shapes")

names = ["projections", "standard", "kernel", "8 bits"]; shapes = {k: s for k, s in layer_shapes(c).items() if k.startswith(("self", "input"))}; w_in = [r.bf16(bf(rng.normal(0, 0.02, s))) for s in shapes.values()]; low = rest_types(c, 8); w_low = [Buffer.from_numpy(rng.integers(-127, 128, s, np.int8) if t == DType.int8 else np.full(s, 0.00027, np.float16)).to(r.dev) for k, (t, s) in low.items() if k[0] in "qo"]; w_low = w_in[:1] + [r.bf16(bf(np.ones(c.dim)))] * 2 + w_low; low = {k: low[k] for k in low if k.startswith(("input", "self", "q", "o"))}; kvs = [r.new_kv(L) for _ in range(c.layers)]
def graph(v):
    use = low if v == "8 bits" else {k: (BF, s) for k, s in shapes.items()}
    with Graph("time_" + v.replace(" ", "_"), custom_extensions=EXT, input_types=[TensorType(BF, ["tokens", c.dim], GPU), i64, *(TensorType(t, s, GPU) for t, s in use.values()), *[kv_type] * c.layers]) as g:
        x, start, *w = (t.tensor for t in g.inputs[:2 + len(use)]); w = dict(zip(use, w)); n = x.shape[0]; pos = ops.range(0, ops.shape_to_tensor([n])[0], 1, out_dim=n, dtype=DType.int64, device=GPU) + start.to(GPU)
        for kv in g.inputs[2 + len(use):]:
            y = rms_norm(x, w["input_layernorm"], c.eps)
            x = x + (linear(linear(y, w["self_attn.q_proj"]) + linear(y, w["self_attn.k_proj"]) + linear(y, w["self_attn.v_proj"]), w["self_attn.o_proj"]) if v == "projections" else attention_8(y, w, kv.buffer, start, pos, c) if v == "8 bits" else attention(y, w, kv.buffer, start, pos, L, c, attend if v == "kernel" else None))
        g.output(ops.argmax(x[-1, :], axis=-1))
    return g
models = {v: r.load(graph(v)) for v in names}; x = r.bf16(bf(rng.standard_normal((1, c.dim)))); rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 40; say("built")
for at in (30, 200, 480):
    ms = {v: [] for v in names}
    for _ in range(rounds):
        for v in rng.permutation(names):
            a = []
            for i in range(24): t = time.perf_counter(); models[v].execute(x, Buffer.from_numpy(np.array(at + i, np.int64)), *(w_low if v == "8 bits" else w_in), *kvs)[0].to(CPU()).to_numpy(); a.append(time.perf_counter() - t)
            ms[v].append(np.median(a[4:]) * 1e3)
    say(f"position {at:3d}: " + "  ".join(f"{v} {np.median(a):.2f} ms" for v, a in ms.items()) + f"   saved {np.median(np.array(ms['standard']) - ms['kernel']):.2f} ms a token")
