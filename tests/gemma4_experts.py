"""Gemma 4's experts in the expert cache: right answers from the real 4-bit weights, then the time for one token.

Usage: MODELS=DIR ./run.sh tests/gemma4_experts.py /models/FILE.gguf check|time [slots]
check   two layers, compared with NumPy, while the cache keeps replacing experts
time    all 30 layers with random weights (about 8 GB of VRAM at 76 slots), at several hit rates
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path[0] = str(Path(__file__).resolve().parents[1])
from engine.engine import *  # noqa: E402,F403
from engine.gguf import *  # noqa: E402,F403

c = SimpleNamespace(dim=2816, ffn=704, experts=128, k=8); slots = int(sys.argv[3]) if len(sys.argv) > 3 else 76; U8 = DType.uint8; say = lambda *a: print(*a, flush=True)
shapes = [2 * c.ffn, c.dim * 9 // 16], [c.dim, c.ffn * 9 // 16]; dev = Accelerator(); session = InferenceSession(devices=[dev]); rng = np.random.default_rng(0)
bf = lambda a: (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16); f32 = lambda u: (u.astype(np.uint32) << 16).view(np.float32)
put = lambda a: Buffer.from_numpy(np.ascontiguousarray(a)).to(dev); state = lambda n: put(np.zeros((n, WIDTH), np.int32)); one = put(np.ones((1, 1), np.float32))


def graph(layers):
    cpu = DeviceRef.CPU(); per = [BufferType(U8, [slots, *s], GPU) for s in shapes] + [TensorType(U8, [c.experts, *s], cpu) for s in shapes]
    with Graph("gemma_experts", custom_extensions=KERNELS, input_types=[TensorType(BF, ["tokens", c.dim], GPU), TensorType(F32, ["tokens", c.k], GPU), TensorType(DType.int32, [layers, "tokens", c.k], GPU),
                                                                                      BufferType(DType.int32, [layers, WIDTH], GPU), TensorType(F32, [1, 1], GPU)] + per * layers) as g:
        x, weight, index, st, s = g.inputs[:5]; out = []
        for l in range(layers):
            p = g.inputs[5 + 4 * l:9 + 4 * l]; out.append(moe_while_copying(x.tensor, weight.tensor, index.tensor[l], l, st.buffer, [p[0].buffer, p[1].buffer], [p[2].tensor, p[3].tensor], [s.tensor] * 2, c, gelu=True))
        g.output(ops.stack(out) if layers < 10 else sum(out[1:], out[0]))
    return session.init(session.compile(g))


def check():
    f = GGUF(sys.argv[1]); layers = (0, 29); real, hosts = [], []
    for l in layers:
        raw = [np.array(f.raw(f"blk.{l}.ffn_{n}_exps.weight")[0]) for n in ("gate_up", "down")]; host = [pinned(dev, U8, [c.experts, *s]) for s in shapes]
        for r, h in zip(raw, host):
            for e in range(c.experts): pack(r[e], h.to_numpy()[e])
        real.append(raw); hosts.append(host)
    say("weights read"); model = graph(len(layers)); st = state(len(layers)); pools = [[Buffer(U8, [slots, *s], device=dev) for s in shapes] for _ in layers]; worst = 0; plain = {}; put16 = lambda a: put(a).view(BF)
    for call in range(24):
        n = int(rng.integers(1, 9)) if call % 3 else int(rng.integers(30, 60)); x = bf(rng.standard_normal((n, c.dim)) * 0.5); w = rng.random((n, c.k), np.float32); index = np.array([[rng.choice(c.experts, c.k, replace=False) for _ in range(n)] for _ in layers], np.int32)
        got = f32(model.execute(put16(x), put(w), put(index), st, one, *(b for p, h in zip(pools, hosts) for b in (*p, *h)))[0].view(DType.uint16).to(CPU()).to_numpy())
        for l in range(len(layers)):
            want = np.zeros((n, c.dim))
            for t in range(n):
                for j, e in enumerate(index[l, t]):
                    if (l, e) not in plain: plain[l, e] = [unpack(*split(r[e])) for r in real[l]]
                    gu, dn = plain[l, e]; h = (gu @ f32(x[t])).astype(np.float64); a, b = h[:c.ffn], h[c.ffn:]
                    want[t] += w[t, j] * (dn @ (0.5 * a * (1 + np.tanh(np.sqrt(2 / np.pi) * (a + 0.044715 * a ** 3))) * b).astype(np.float32))
            err = np.linalg.norm(got[l] - want) / np.linalg.norm(want); worst = max(worst, err); assert err < (1e-2 if n == 1 else 2e-2), (call, l, n, err)
    s = st.to(CPU()).to_numpy(); held = wrong = 0
    for l in range(len(layers)):
        for p, h in zip(pools[l], hosts[l]):
            p, h = p.to(CPU()).to_numpy(), h.to_numpy()
            for slot, o in enumerate(s[l, OWNER:OWNER + slots]):
                if o: held += 1; wrong += not np.array_equal(p[slot], h[o - 1])
    say(f"24 calls of 1 to 60 tokens, {len(layers)} layers: largest error {worst:.2%} (many tokens at once: x and the middle are rounded to 8 bits)"); say(f"{s[:, TOTAL_MISS].sum()} of {s[:, TOTAL_NEED].sum()} experts copied, {s[:, OVERFLOW].sum()} calls refused; {held} matrices in VRAM, {wrong} differ from RAM"); assert not wrong and s[:, TOTAL_MISS].sum() > 300


def timing():
    L = 30; host = [[pinned(dev, U8, [c.experts, *s]) for s in shapes] for _ in range(2)]                    # two layers' worth of RAM serves all 30
    for h in host:
        for b in h: b.to_numpy()[:] = rng.integers(0, 256, b.shape, np.uint8); v = b.to_numpy().reshape(c.experts, -1); at = v.shape[1] // 9 * 8; v[:, at:] = np.full((v.shape[1] - at) // 2, 0.005, np.float16).view(np.uint8)
    pools = [[Buffer(U8, [slots, *s], device=dev) for s in shapes] for _ in range(L)]; st = state(L); t = time.time(); model = graph(L); say(f"built in {time.time() - t:.0f}s")
    x = put(bf(rng.standard_normal((1, c.dim)) * 0.5)).view(BF); w = put(np.full((1, c.k), 1 / c.k, np.float32)); rest = [b for l in range(L) for b in (*pools[l], *host[l % 2])]
    def run(index): return model.execute(x, w, index, st, one, *rest)[0].to(CPU())
    for cold in (0, 0.03, 0.08, 0.15, 0.25):
        hot = slots - 12; idx = []                             # most requests go to `hot` experts, a share `cold` to the others
        for _ in range(160):
            a = np.array([rng.choice(hot, c.k, replace=False) for _ in range(L)]); m = rng.random(a.shape) < cold; b = np.array([hot + rng.choice(c.experts - hot, c.k, replace=False) for _ in range(L)]); idx.append(put(np.where(m, b, a)[:, None].astype(np.int32)))
        for i in idx[:60]: run(i)
        s0 = st.to(CPU()).to_numpy(); ms = []
        for i in idx[60:]: t = time.perf_counter(); run(i); ms.append((time.perf_counter() - t) * 1e3)
        s1 = st.to(CPU()).to_numpy(); need, miss = ((s1 - s0)[:, k].sum() for k in (TOTAL_NEED, TOTAL_MISS)); assert (s1[:, OVERFLOW] == 0).all()
        say(f"hit rate {1 - miss / need:6.1%}, {miss / 100:5.1f} copied a token: median {np.median(ms):5.2f} ms, mean {np.mean(ms):5.2f}")


{"check": check, "time": timing}[sys.argv[2]]()
