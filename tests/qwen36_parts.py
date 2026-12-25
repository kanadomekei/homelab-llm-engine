"""Qwen3.6's own parts against NumPy: experts with Q4_K weights, and linear attention.

Usage: [MODELS=DIR] ./run.sh tests/qwen36_parts.py [/models/FILE.gguf]    (without the file: random weights)
"""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np
from max.driver import Buffer
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType

from engine import layers as L
from engine.bf16 import from_bf16, to_bf16
from engine.cache import OVERFLOW, TOTAL_MISS, TOTAL_NEED, WIDTH, new_state, pinned
from engine.engine import Runtime, to_host
from engine.gguf import GGUF, pack_k, unpack_k
from engine.layers import BF, F32, GPU, KERNELS, Q4_K, U8, delta, moe_while_copying
from engine.modules import expert_shapes
from support.checks import cache_contents, relative_error

c = SimpleNamespace(dim=2048, ffn=512, experts=256, k=8)
SLOTS = 60
r = Runtime()
rng = np.random.default_rng(0)


def say(*a):
    print(*a, flush=True)


def random_blocks(rows, columns):
    """Q4_K blocks as in a file: about as many weights above zero as below."""
    b = rng.integers(0, 256, (c.experts, rows, columns // 256, 144), np.uint8)
    b[..., :4] = np.array([2e-4, 1.5e-3], np.float16).view(np.uint8)
    return b.reshape(c.experts, rows, -1)


def matrices():
    """One layer's gate, up and down as in the file."""
    if len(sys.argv) > 1:
        f = GGUF(sys.argv[1])
        return [np.array(f.raw(f"blk.12.ffn_{m}_exps.weight")[0]) for m in ("gate", "up", "down")]
    return [random_blocks(c.ffn, c.dim), random_blocks(c.ffn, c.dim), random_blocks(c.dim, c.ffn)]


def expert_graph():
    types = [
        TensorType(BF, ["tokens", c.dim], GPU),
        TensorType(F32, ["tokens", c.k], GPU),
        TensorType(DType.int32, ["tokens", c.k], GPU),
        TensorType(F32, [1, 1], GPU),
        BufferType(DType.int32, [1, WIDTH], GPU),
        *(BufferType(U8, [SLOTS, *s], GPU) for s in expert_shapes(c)),
        *(TensorType(U8, [c.experts, *s], DeviceRef.CPU()) for s in expert_shapes(c)),
    ]
    with Graph("qwen36_experts", custom_extensions=KERNELS, input_types=types) as g:
        x, weight, index, one, state, a, b, *hosts = g.inputs
        pools, hosts, unused = [a.buffer, b.buffer], [t.tensor for t in hosts], [one.tensor] * 2
        x, weight, index, state = x.tensor, weight.tensor, index.tensor, state.buffer
        g.output(moe_while_copying(x, weight, index, 0, state, pools, hosts, unused, c, form=Q4_K))
    return g


def experts():
    gate, up, down = matrices()
    hosts = [pinned(r.dev, U8, [c.experts, *s]) for s in expert_shapes(c)]
    for e in range(c.experts):
        pack_k(np.concatenate([gate[e], up[e]]), hosts[0].to_numpy()[e])
        pack_k(down[e], hosts[1].to_numpy()[e])
    pools = [Buffer(U8, [SLOTS, *s], device=r.dev) for s in expert_shapes(c)]
    model, state, plain = r.load(expert_graph()), r.put(new_state(1)), {}
    one, worst = r.put(np.ones((1, 1), np.float32)), {1: 0, 40: 0}
    for call in range(24):
        n = 1 if call % 2 else int(rng.integers(2, 41))
        x, weight = to_bf16(rng.standard_normal((n, c.dim))), rng.random((n, c.k), np.float32)
        index = np.array([rng.choice(c.experts, c.k, replace=False) for _ in range(n)], np.int32)
        got = model.execute(r.put_bf16(x), r.put(weight), r.put(index), one, state, *pools, *hosts)[0]
        want = np.zeros((n, c.dim))
        for t in range(n):
            for share, e in zip(weight[t], index[t]):
                if e not in plain:
                    plain[e] = [unpack_k(m[e]) for m in (gate, up, down)]
                a, b = (m @ from_bf16(x[t]) for m in plain[e][:2])
                want[t] += share * (plain[e][2] @ (a / (1 + np.exp(-a)) * b))
        many = 1 if n == 1 else 40
        worst[many] = max(worst[many], relative_error(to_host(got), want))
    held, wrong = cache_contents(state, [(pools, hosts)])
    done = to_host(state)[0]
    say(f"experts, 24 calls: largest error {worst[1]:.2%} for one token, {worst[40]:.2%} for many")
    say(
        f"{done[TOTAL_MISS]} of {done[TOTAL_NEED]} experts copied, {done[OVERFLOW]} calls refused; "
        f"{held} matrices in VRAM, {wrong} differ from RAM"
    )
    return max(worst.values()) < 0.02 and not wrong and not done[OVERFLOW]


def plain_delta(x, mix, rate, bias, norm, eps, s, window):
    """The formula written out, for tokens x from the state s and the last three tokens' `window`. Returns the answers and both as they are afterwards."""
    heads, keys, d, mixed = L.DELTA_HEADS, L.DELTA_KEYS, L.DELTA_HEAD, L.DELTA_MIXED
    silu, out = lambda a: a / (1 + np.exp(-a)), []
    before = np.concatenate([window, x[:, :mixed]])
    for t in range(len(x)):
        qkv = silu((before[t : t + 4] * mix).sum(0)).reshape(-1, d)
        q, k, v = np.split(qkv, [keys, 2 * keys])
        q, k = (
            np.tile(a / np.sqrt((a * a).sum(-1, keepdims=True) + 1e-6), (heads // keys, 1)) for a in (q, k)
        )
        gate, beta, a = np.split(x[t, mixed:], [heads * d, heads * d + heads])
        s = s * np.exp(-rate * np.log1p(np.exp(a + bias)))[:, None, None]
        beta = 1 / (1 + np.exp(-beta))
        new = (v - np.einsum("hvk,hk->hv", s, k)) * beta[:, None]
        s = s + np.einsum("hv,hk->hvk", new, k)
        y = np.einsum("hvk,hk->hv", s, q / np.sqrt(d))
        y = y / np.sqrt((y * y).mean(-1, keepdims=True) + eps) * norm
        out.append(y.reshape(-1) * silu(gate))
    return np.array(out), s, before[-3:]


def linear_attention():
    heads, d, eps = L.DELTA_HEADS, L.DELTA_HEAD, 1e-6
    types = [
        TensorType(BF, ["tokens", L.DELTA_IN], GPU),
        BufferType(F32, [L.DELTA_MEMORY], GPU),
        TensorType(F32, [4, L.DELTA_MIXED], GPU),
        TensorType(F32, [2 * heads + d + 1], GPU),
        TensorType(DType.int64, [1], GPU),
    ]
    with Graph("delta", custom_extensions=KERNELS, input_types=types) as g:
        x, memory, mix, extra, start = g.inputs
        g.output(delta(x.tensor, memory.buffer, mix.tensor, extra.tensor, start.tensor))
    model = r.load(g)
    mix = rng.standard_normal((4, L.DELTA_MIXED)).astype(np.float32)
    rate, bias = np.exp(rng.uniform(0, 2.7, heads)), rng.uniform(-7, -2, heads)
    norm = rng.uniform(0.5, 1.5, d)
    extra = r.put(np.concatenate([rate, bias, norm, [eps]]).astype(np.float32))
    # it begins with rubbish, which position 0 must not see
    memory = r.put(rng.standard_normal(L.DELTA_MEMORY).astype(np.float32))
    on_gpu, worst = r.put(mix), 0
    for sizes in ([1, 1, 1, 1, 2, 1], [70, 1, 1, 33], [2, 5, 1]):
        s, before, at = np.zeros([heads, d, d]), np.zeros([3, L.DELTA_MIXED]), 0
        for n in sizes:
            x = to_bf16(rng.standard_normal((n, L.DELTA_IN)))
            got = model.execute(r.put_bf16(x), memory, on_gpu, extra, r.put(np.array([at])))[0]
            want, s, before = plain_delta(from_bf16(x), mix, rate, bias, norm, eps, s, before)
            worst, at = max(worst, relative_error(to_host(got), want)), at + n
    say(f"linear attention, 13 steps: largest error {worst:.2%}")
    for n in (1, 2048):
        x, at, times = r.put_bf16(to_bf16(rng.standard_normal((n, L.DELTA_IN)))), r.put(np.array([5])), []
        for _ in range(5):
            r.dev.synchronize()
            t = time.perf_counter()
            model.execute(x, memory, on_gpu, extra, at)
            r.dev.synchronize()
            times.append(time.perf_counter() - t)
        say(f"{n} tokens: {min(times) * 1e3:.2f} ms a layer")
    return worst < 0.01


good = [linear_attention(), experts()]
say("OK" if all(good) else "FAIL")
sys.exit(not all(good))
