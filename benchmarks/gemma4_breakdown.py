"""Splits the time of one Gemma 4 step (one token, or many of a prompt) into parts, by adding them one at a time. All experts used are in VRAM, so nothing is copied.

Random weights, shared between the layers: about 2 GB of VRAM and 1 GB of RAM. The variants run in turn, so a busy PC slows all of them alike.
"sent" is how long the CPU needs to hand the work to the GPU; the GPU computes meanwhile.
Usage: MODELS=DIR ./run.sh benchmarks/gemma4_breakdown.py /models/FILE.gguf [rounds] [position] [tokens at once]    (only the sizes are read from the file)
"""
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
from engine.engine import *
from engine.models import gemma4
from engine.models.gemma4 import *

say = lambda *a: print(*a, flush=True); rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 25; at = int(sys.argv[3]) if len(sys.argv) > 3 else 200; n = int(sys.argv[4]) if len(sys.argv) > 4 else 1
c = Config(GGUF(sys.argv[1])); dev = Accelerator(); session = InferenceSession(devices=[dev]); rng = np.random.default_rng(0); S, LEN = c.experts, 2048
put = lambda a: Buffer.from_numpy(np.ascontiguousarray(a)).to(dev)
def packed(shape, into=None):
    """Random 4-bit weights with small scales."""
    a = np.empty(shape, np.uint8) if into is None else into; flat = a.reshape(-1, shape[-2] * shape[-1]); cut = flat.shape[1] // 9 * 8
    flat[:, :cut] = rng.integers(0, 256, cut, np.uint8); flat[:, cut:] = np.full((flat.shape[1] - cut) // 2, 0.004, np.float16).view(np.uint8); return a
hosts = [pinned(dev, U8, [c.experts, *s]) for s in ([2 * c.ffn, c.dim * 9 // 16], [c.dim, c.ffn * 9 // 16])]
for h in hosts: packed(h.shape, h.to_numpy())
pools = [p.to(dev) for p in hosts]; kinds = {}
for l in range(c.layers):
    if c.near[l] not in kinds:
        ts = layer_types(c, l); kinds[c.near[l]] = [put(np.zeros((2, LEN, c.kv_heads[l], c.head_dim[l]), np.uint16)).view(BF), *pools, *hosts,
                                                    *(put(packed(s) if t == U8 else (rng.standard_normal(s) * 0.02).astype(np.float32) if k == "gate" else np.ones(s, np.float32)) for k, (t, s) in ts.items())]
state = np.zeros((c.layers, WIDTH), np.int32); state[:, OWNER:OWNER + S] = np.arange(S) + 1
inputs = [put(state), put(np.ones((1, 1), np.float32)), put(np.ones(c.dim, np.float32)), put(packed((c.vocab, c.dim * 9 // 16)))] + sum((kinds[c.near[l]] for l in range(c.layers)), [])
x = put(rng.standard_normal((n, c.dim)).astype(np.float32)); start = put(np.array([at], np.int64))
PARTS = ["head", "attention", "dense", "choosing", "experts"]


def variant(parts):
    def layer(x, w, kv, start, pos, l, state, pools, hosts, one, c):
        norm = lambda t, name: rms_norm(t.cast(F32), w[name], c.eps)
        if parts > 1: x = x + norm(attention(norm(x, "attn_norm").cast(BF), w, kv, start, pos, c, l), "attn_post")
        if parts > 2:
            a = linear_4(norm(x, "ffn_norm").cast(BF), w["gate_up"]).cast(F32); y = norm(linear_4((ops.gelu(a[:, :c.dense], approximate="tanh") * a[:, c.dense:]).cast(BF), w["down"]), "ffn_post")
        if parts > 3: weight, index = route(x, w, c)
        if parts == 4: y = y + ops.sum(weight * index.cast(F32), axis=-1)
        if parts > 4: y = y + norm(moe_while_copying(norm(x, "moe_norm").cast(BF), weight, index, l, state, pools, hosts, [one] * 2, c, gelu=True), "moe_post")
        return (x + norm(y, "both_post")) * w["out_scale"] if parts > 2 else x
    old, gemma4.layer = gemma4.layer, layer
    try: return session.init(session.compile(model_graph(c, S, LEN)))
    finally: gemma4.layer = old


t = time.time(); models = [variant(i + 1) for i in range(len(PARTS))]; say(f"built in {time.time() - t:.0f}s"); total, sent = np.zeros((2, rounds, len(PARTS)))
for r in range(-1, rounds):
    for i in rng.permutation(len(PARTS)):
        a = []
        for _ in range(12 if n == 1 else 3):
            t = time.perf_counter(); out = models[i].execute(x, start, *inputs); b = time.perf_counter(); out[1].to(CPU()).to_numpy(); a.append((time.perf_counter() - t, b - t))
        if r >= 0: total[r, i], sent[r, i] = np.median(a[3 if n == 1 else 1:], 0) * 1e3
for i, p in enumerate(PARTS):
    d = total[:, i] - (total[:, i - 1] if i else 0); say(f"{p:10s} {np.median(d):5.2f} ms ({np.percentile(d, 5):5.2f} to {np.percentile(d, 95):5.2f})   up to here {np.median(total[:, i]):5.2f}, sent in {np.median(sent[:, i]):5.2f}")
