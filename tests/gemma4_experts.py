"""Gemma 4's experts in the expert cache: right answers from the real 4-bit weights, then the time for one token.

Usage: MODELS=DIR ./run.sh tests/gemma4_experts.py /models/FILE.gguf check|time [slots]
check   two layers, compared with NumPy, while the cache keeps replacing experts
time    all 30 layers with random weights (about 8 GB of VRAM at 76 slots), at several hit rates
"""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np
from max.driver import Buffer
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

from engine.bf16 import from_bf16, to_bf16
from engine.cache import OVERFLOW, TOTAL_MISS, TOTAL_NEED, WIDTH, new_state, pinned
from engine.engine import Runtime, to_host
from engine.gguf import GGUF, pack, split, unpack
from engine.layers import BF, F32, GPU, KERNELS, U8, moe_while_copying
from engine.models.gemma4 import expert_shapes
from support.checks import cache_contents, relative_error

c = SimpleNamespace(dim=2816, ffn=704, experts=128, k=8)
slots = int(sys.argv[3]) if len(sys.argv) > 3 else 76
shapes = expert_shapes(c)
r = Runtime()
rng = np.random.default_rng(0)
one = r.put(np.ones((1, 1), np.float32))


def say(*a):
    print(*a, flush=True)


def expert_graph(layers):
    """Every layer's experts on the same x. A few layers give their outputs one by one, many only the sum."""
    types = [
        TensorType(BF, ["tokens", c.dim], GPU),
        TensorType(F32, ["tokens", c.k], GPU),
        TensorType(DType.int32, [layers, "tokens", c.k], GPU),
        BufferType(DType.int32, [layers, WIDTH], GPU),
        TensorType(F32, [1, 1], GPU),
    ]
    per_layer = [BufferType(U8, [slots, *s], GPU) for s in shapes]
    per_layer += [TensorType(U8, [c.experts, *s], DeviceRef.CPU()) for s in shapes]
    with Graph("gemma_experts", custom_extensions=KERNELS, input_types=types + per_layer * layers) as g:
        x, weight, index, state, scale = g.inputs[: len(types)]
        out = []
        for l in range(layers):
            at = len(types) + l * len(per_layer)
            pool_a, pool_b, host_a, host_b = g.inputs[at : at + len(per_layer)]
            pools, hosts = [pool_a.buffer, pool_b.buffer], [host_a.tensor, host_b.tensor]
            layer_index, scales = index.tensor[l], [scale.tensor] * 2
            out.append(
                moe_while_copying(
                    x.tensor, weight.tensor, layer_index, l, state.buffer, pools, hosts, scales, c, gelu=True
                )
            )
        g.output(ops.stack(out) if layers < 10 else sum(out[1:], out[0]))
    return g


def empty_pools():
    return [Buffer(U8, [slots, *s], device=r.dev) for s in shapes]


def plain_expert(x, gate_up, down):
    """One expert's output for one token, in NumPy."""
    h = (gate_up @ x).astype(np.float64)
    a, b = h[: c.ffn], h[c.ffn :]
    gelu = 0.5 * a * (1 + np.tanh(np.sqrt(2 / np.pi) * (a + 0.044715 * a**3)))
    return down @ (gelu * b).astype(np.float32)


def check():
    f, layers = GGUF(sys.argv[1]), (0, 29)
    real = [[np.array(f.raw(f"blk.{l}.ffn_{n}_exps.weight")[0]) for n in ("gate_up", "down")] for l in layers]
    hosts = [[pinned(r.dev, U8, [c.experts, *s]) for s in shapes] for _ in layers]
    for raw, host in zip(real, hosts):
        for matrices, into in zip(raw, host):
            for e in range(c.experts):
                pack(matrices[e], into.to_numpy()[e])
    say("weights read")
    model, state = r.load(expert_graph(len(layers))), r.put(new_state(len(layers)))
    pools = [(empty_pools(), host) for host in hosts]
    worst, plain = 0, {}
    for call in range(24):
        n = int(rng.integers(1, 9)) if call % 3 else int(rng.integers(30, 60))
        x = to_bf16(rng.standard_normal((n, c.dim)) * 0.5)
        weight = rng.random((n, c.k), np.float32)
        pick = lambda: rng.choice(c.experts, c.k, replace=False)
        index = np.array([[pick() for _ in range(n)] for _ in layers], np.int32)
        buffers = [b for pool, host in pools for b in (*pool, *host)]
        got = to_host(model.execute(r.put_bf16(x), r.put(weight), r.put(index), state, one, *buffers)[0])
        for l in range(len(layers)):
            want = np.zeros((n, c.dim))
            for t in range(n):
                for share, e in zip(weight[t], index[l, t]):
                    if (l, e) not in plain:
                        plain[l, e] = [unpack(*split(raw[e])) for raw in real[l]]
                    want[t] += share * plain_expert(from_bf16(x[t]), *plain[l, e])
            error = relative_error(got[l], want)
            assert error < (1e-2 if n == 1 else 2e-2), (call, l, n, error)
            worst = max(worst, error)
    held, wrong = cache_contents(state, pools)
    done = to_host(state)
    copied = done[:, TOTAL_MISS].sum()
    say(
        f"24 calls of 1 to 60 tokens, {len(layers)} layers: largest error {worst:.2%} "
        "(many tokens at once: x and the middle are rounded to 8 bits)"
    )
    say(
        f"{copied} of {done[:, TOTAL_NEED].sum()} experts copied, {done[:, OVERFLOW].sum()} calls refused; "
        f"{held} matrices in VRAM, {wrong} differ from RAM"
    )
    assert not wrong and copied > 300


def random_experts():
    """One layer's experts in pinned RAM: random weights, small scales."""
    hosts = [pinned(r.dev, U8, [c.experts, *s]) for s in shapes]
    for b in hosts:
        flat = b.to_numpy().reshape(c.experts, -1)
        weights = flat.shape[1] // 9 * 8
        flat[:, :weights] = rng.integers(0, 256, (c.experts, weights), np.uint8)
        flat[:, weights:] = np.full((flat.shape[1] - weights) // 2, 0.005, np.float16).view(np.uint8)
    return hosts


def timing():
    layers = 30
    hosts = [random_experts() for _ in range(2)]  # two layers' worth of RAM serves all 30
    buffers = [b for l in range(layers) for b in (*empty_pools(), *hosts[l % 2])]
    state = r.put(new_state(layers))
    t = time.time()
    model = r.load(expert_graph(layers))
    say(f"built in {time.time() - t:.0f}s")
    x = r.put_bf16(to_bf16(rng.standard_normal((1, c.dim)) * 0.5))
    weight = r.put(np.full((1, c.k), 1 / c.k, np.float32))

    def picks(cold):
        """Most requests go to `hot` experts, a share `cold` to the others."""
        hot = slots - 12
        often = np.array([rng.choice(hot, c.k, replace=False) for _ in range(layers)])
        rare = np.array([hot + rng.choice(c.experts - hot, c.k, replace=False) for _ in range(layers)])
        mixed = np.where(rng.random(often.shape) < cold, rare, often)
        return r.put(mixed[:, None].astype(np.int32))

    def milliseconds(index):
        t = time.perf_counter()
        to_host(model.execute(x, weight, index, state, one, *buffers)[0])
        return (time.perf_counter() - t) * 1e3

    for cold in (0, 0.03, 0.08, 0.15, 0.25):
        steps = [picks(cold) for _ in range(160)]
        for index in steps[:60]:
            milliseconds(index)
        before = to_host(state)
        ms = [milliseconds(index) for index in steps[60:]]
        after = to_host(state)
        need, miss = ((after - before)[:, k].sum() for k in (TOTAL_NEED, TOTAL_MISS))
        assert (after[:, OVERFLOW] == 0).all()
        say(
            f"hit rate {1 - miss / need:6.1%}, {miss / len(ms):5.1f} copied a token: "
            f"median {np.median(ms):5.2f} ms, mean {np.mean(ms):5.2f}"
        )


{"check": check, "time": timing}[sys.argv[2]]()
