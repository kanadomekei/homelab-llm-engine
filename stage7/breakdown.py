"""Where does one token's time go when every expert is in VRAM in 8 bits? Adds the model's parts one at a time.

Random weights, no disk. The variants run in turn, so a busy PC slows all of them alike. Usage: breakdown.py MODEL [rounds] [variant,...] [experts]
With fewer experts per layer the real work stays the same (8 are used), but fewer GPU blocks start only to find nothing to do.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stage3"))
from engine import *  # noqa: E402,F403

r = object.__new__(Runtime); r.c, r.dev = Config(sys.argv[1]), Accelerator(); r.session = InferenceSession(devices=[r.dev]); c = r.c; N = c.experts = int(sys.argv[4]) if len(sys.argv) > 4 else c.experts
ORDER = {"head": "the last step: choosing the word", "projections": "attention: its four products", "attention": "attention: the rest",
         "route": "choosing the experts", "resolve": "looking up the slots", "sort": "sorting tokens by expert and back", "full": "the experts themselves"}
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 25; names = sys.argv[3].split(",") if len(sys.argv) > 3 else list(ORDER)


def graph(v):
    level = list(ORDER).index(v); max_len = 512; shapes = layer_shapes(c); cpu = DeviceRef.CPU(); gu, dn = [2 * c.ffn, c.dim], [c.dim, c.ffn]
    per = [BufferType(BF, [2, max_len, c.heads, c.head_dim], GPU), BufferType(DType.int8, [N, *gu], GPU), BufferType(DType.int8, [N, *dn], GPU), TensorType(DType.int8, [N, *gu], cpu), TensorType(DType.int8, [N, *dn], cpu),
           *(TensorType(F32, s, GPU) for s in scale_shapes(c, 8)), *(TensorType(BF, s, GPU) for s in shapes.values())]
    with Graph("breakdown_" + v, custom_extensions=[ROOT / "stage1/kernels", ROOT / "stage3/kernels"], input_types=[TensorType(BF, ["tokens", c.dim], GPU), TensorType(DType.int64, [], cpu), BufferType(DType.int32, [c.layers, WIDTH], GPU),
                                                                                       TensorType(BF, [c.dim], GPU), TensorType(BF, [c.vocab, c.dim], GPU)] + per * c.layers) as g:
        x, start, state, norm, lm = g.inputs[:5]; x, start, n = x.tensor, start.tensor, x.tensor.shape[0]
        pos = ops.range(0, ops.shape_to_tensor([n])[0], 1, out_dim=n, dtype=DType.int64, device=GPU) + start.to(GPU)
        for l in range(c.layers if level else 0):
            kv, *b, sa, sb = g.inputs[5 + l * len(per):12 + l * len(per)]; w = {k: t.tensor for k, t in zip(shapes, g.inputs[12 + l * len(per):])}
            y = rms_norm(x, w["input_layernorm"], c.eps)
            if v == "projections": x = x + linear(linear(y, w["self_attn.q_proj"]) + linear(y, w["self_attn.k_proj"]) + linear(y, w["self_attn.v_proj"]), w["self_attn.o_proj"]); continue
            x = x + attention(y, w, kv.buffer, start, pos, max_len, c, attend)
            if level < 3: continue
            y = rms_norm(x, w["post_attention_layernorm"], c.eps); weight, index = route(y, w["mlp.gate"], c)
            if v == "full": x = x + moe_while_copying(y, weight, index, l, state.buffer, [b[0].buffer, b[1].buffer], [b[2].tensor, b[3].tensor], [sa.tensor, sb.tensor], c); continue
            slot = index
            if level >= 4:
                u32 = lambda a: ops.constant(a, DType.uint32, device=cpu)
                slot = ops.inplace_custom("expert_cache.resolve", device=GPU, values=[index, state.buffer, u32(l), u32(N), u32(N)], out_types=[TensorType(DType.int32, index.shape, GPU)])[0].tensor
            if level >= 5:
                order, _, restore, *_ = moe_create_indices(ops.reshape(slot, [-1]), N)
                x = x + moe_finalize(ops.gather(y, (order // c.k).cast(DType.int32), axis=0), restore, weight, BF)
            else: x = x + ops.sum(weight, axis=-1).cast(BF) * y
        g.output(ops.argmax(linear(rms_norm(x, norm.tensor, c.eps), lm.tensor).cast(F32)[-1, :], axis=-1))
    return g


rng = np.random.default_rng(0); base = (rng.normal(0, 0.02, 1 << 24).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16); raw = rng.integers(-127, 128, 1 << 26, np.int8)
def some(shape): n = int(np.prod(shape)); at = int(rng.integers(0, 1 << 20)); return r.bf16(np.resize(base[at:], n).reshape(shape))
def bytes_(shape): return Buffer.from_numpy(np.resize(raw[int(rng.integers(0, 1 << 20)):], int(np.prod(shape))).reshape(shape)).to(r.dev)
state = np.zeros((c.layers, WIDTH), np.int32); state[:, OWNER:OWNER + N] = np.arange(N) + 1
tail = [some([c.dim]), some([c.vocab, c.dim])]; state = Buffer.from_numpy(state).to(r.dev); one = [pinned(r.dev, DType.int8, [N, 2 * c.ffn, c.dim]), pinned(r.dev, DType.int8, [N, c.dim, c.ffn])]   # never read: nothing is missing
scale = [Buffer.from_numpy(np.full(s, 0.00027, np.float32)).to(r.dev) for s in scale_shapes(c, 8)]
layers = [[bytes_([N, 2 * c.ffn, c.dim]), bytes_([N, c.dim, c.ffn]), *one, *scale, *(some(s) for s in layer_shapes(c).values())] for _ in range(c.layers)]
xs = [some([1, c.dim]) for _ in range(16)]; kv = [r.new_kv(512) for _ in range(c.layers)]; r.dev.synchronize()
models = {}
for v in names: t = time.time(); models[v] = r.load(graph(v)); print(f"{v} built in {time.time() - t:.0f}s", flush=True)
total, sent = {v: [] for v in names}, {v: [] for v in names}
for k in range(rounds):
    for v in rng.permutation(names):
        m = models[v]; inputs = [state, *tail, *(b for l in range(c.layers) for b in (kv[l], *layers[l]))]; a, s = [], []
        for i in range(24):
            t = time.perf_counter(); out = m.execute(xs[i % 16], Buffer.from_numpy(np.array(i + 60, np.int64)), *inputs); s.append(time.perf_counter() - t); out[0].to(CPU()).to_numpy(); a.append(time.perf_counter() - t)
        total[v].append(np.median(a[4:]) * 1e3); sent[v].append(np.median(s[4:]) * 1e3)
print(f"\n{'up to this part':16s}{'total ms':>9s}{'added':>8s}   95% range of the added time    CPU busy sending"); before = np.zeros(rounds)
for v in names:
    a = np.array(total[v]); d = a - before; boot = [np.median(rng.choice(d, rounds)) for _ in range(1000)]; before = a
    print(f"{v:16s}{np.median(a):9.2f}{np.median(d):8.2f}   {np.percentile(boot, 2.5):5.2f} to {np.percentile(boot, 97.5):5.2f}   {np.median(sent[v]):6.2f}   {ORDER[v]}")
