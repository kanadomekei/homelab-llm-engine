"""gpt-oss's own parts against NumPy: experts with MXFP4 weights, biases and their activation, and attention with sinks.

Usage: MODELS=DIR ./run.sh tests/gpt_oss_parts.py [/models/FILE.gguf]    (without the file: random weights)
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np
from max.driver import Buffer
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType

from engine.bf16 import from_bf16, to_bf16
from engine.cache import OVERFLOW, TOTAL_MISS, TOTAL_NEED, WIDTH, new_state, pinned
from engine.engine import Runtime, to_host
from engine.gguf import GGUF, pack_mx, unpack_mx
from engine.layers import BF, CLAMPED, F32, GPU, KERNELS, MXFP4, U8, attend, moe_while_copying
from engine.modules import expert_shapes
from support.checks import cache_contents, relative_error

c = SimpleNamespace(dim=2880, ffn=2880, experts=32, k=4)
SLOTS = 10
r = Runtime()
rng = np.random.default_rng(0)


def say(*a):
    print(*a, flush=True)


def weights():
    """One layer's matrices as in the file (gate above up, down) and their biases."""
    if len(sys.argv) > 1:
        f, name = GGUF(sys.argv[1]), "blk.12.ffn_{}_exps.{}"
        raw = [np.array(f.raw(name.format(m, "weight"))[0]) for m in ("gate", "up", "down")]
        bias = [f.floats(name.format(m, "bias")) for m in ("gate", "up", "down")]
    else:
        raw = [rng.integers(0, 256, (c.experts, c.dim, c.dim // 32, 17), np.uint8) for _ in range(3)]
        for a in raw:
            a[..., 0] = rng.integers(116, 121, a.shape[:-1])
        raw = [a.reshape(c.experts, c.dim, -1) for a in raw]
        bias = [rng.standard_normal((c.experts, c.dim)).astype(np.float32) * 0.1 for _ in range(3)]
    return [np.concatenate(raw[:2], 1), raw[2]], [np.concatenate(bias[:2], 1), bias[2]]


def expert_graph():
    types = [
        TensorType(BF, ["tokens", c.dim], GPU),
        TensorType(F32, ["tokens", c.k], GPU),
        TensorType(DType.int32, ["tokens", c.k], GPU),
        BufferType(DType.int32, [1, WIDTH], GPU),
        *(BufferType(U8, [SLOTS, *s], GPU) for s in expert_shapes(c)),
        *(TensorType(U8, [c.experts, *s], DeviceRef.CPU()) for s in expert_shapes(c)),
        *(TensorType(F32, [c.experts, s[0]], GPU) for s in expert_shapes(c)),
    ]
    with Graph("gpt_oss_experts", custom_extensions=KERNELS, input_types=types) as g:
        x, weight, index, state, a, b, *rest = g.inputs
        rest = [t.tensor for t in rest]
        g.output(
            moe_while_copying(
                *(x.tensor, weight.tensor, index.tensor, 0, state.buffer),
                *([a.buffer, b.buffer], rest[:2], rest[2:], c),
                act=CLAMPED,
                form=MXFP4,
            )
        )
    return g


def experts():
    raw, bias = weights()
    hosts = [pinned(r.dev, U8, [c.experts, *s]) for s in expert_shapes(c)]
    for matrices, host in zip(raw, hosts):
        for e in range(c.experts):
            pack_mx(matrices[e], host.to_numpy()[e])
    pools = [Buffer(U8, [SLOTS, *s], device=r.dev) for s in expert_shapes(c)]
    model, state, plain = r.load(expert_graph()), r.put(new_state(1)), {}
    on_gpu, worst = [r.put(b) for b in bias], {1: 0, 40: 0}
    for call in range(24):
        n = 1 if call % 2 else int(rng.integers(2, 41))
        x = to_bf16(rng.standard_normal((n, c.dim)))
        weight = rng.random((n, c.k), np.float32)
        index = np.array([rng.choice(c.experts, c.k, replace=False) for _ in range(n)], np.int32)
        got = model.execute(r.put_bf16(x), r.put(weight), r.put(index), state, *pools, *hosts, *on_gpu)[0]
        want = np.zeros((n, c.dim))
        for t in range(n):
            for share, e in zip(weight[t], index[t]):
                if e not in plain:
                    plain[e] = [unpack_mx(m[e]) for m in raw]
                gate, up = np.split(plain[e][0] @ from_bf16(x[t]) + bias[0][e], 2)
                gate, up = np.minimum(gate, 7), np.clip(up, -7, 7)
                want[t] += share * (
                    plain[e][1] @ (gate / (1 + np.exp(-1.702 * gate)) * (up + 1)) + bias[1][e]
                )
        error = relative_error(to_host(got), want)
        worst[1 if n == 1 else 40] = max(worst[1 if n == 1 else 40], error)
    held, wrong = cache_contents(state, [(pools, hosts)])
    done = to_host(state)[0]
    say(f"experts, 24 calls: largest error {worst[1]:.2%} for one token, {worst[40]:.2%} for many")
    say(
        f"{done[TOTAL_MISS]} of {done[TOTAL_NEED]} experts copied, {done[OVERFLOW]} calls refused; "
        f"{held} matrices in VRAM, {wrong} differ from RAM"
    )
    return max(worst.values()) < 0.02 and not wrong and not done[OVERFLOW]


def attention():
    heads, kv_heads, d, longest, worst = 64, 8, 64, 700, 0
    types = [
        TensorType(BF, ["tokens", heads, d], GPU),
        BufferType(BF, [2, longest, kv_heads, d], GPU),
        TensorType(DType.int64, [1], GPU),
        TensorType(F32, [heads], GPU),
    ]
    sinks = rng.standard_normal(heads).astype(np.float32) * 3
    kv = to_bf16(rng.standard_normal((2, longest, kv_heads, d)))
    for window in (0, 128):
        with Graph("sinks", custom_extensions=KERNELS, input_types=types) as g:
            q, memory, start, s = g.inputs
            g.output(attend(q.tensor, memory.buffer, start.tensor, window, sinks=s.tensor))
        model = r.load(g)
        for start, n in (0, 1), (0, 30), (5, 1), (300, 1), (300, 17), (650, 50):
            q = to_bf16(rng.standard_normal((n, heads, d)))
            got = to_host(model.execute(*map(r.put_bf16, (q, kv)), r.put(np.array([start])), r.put(sinks))[0])
            keys, values = np.repeat(from_bf16(kv), heads // kv_heads, 2)
            want = np.zeros((n, heads, d))
            for t in range(n):
                at = slice(max(0, start + t + 1 - window) if window else 0, start + t + 1)
                score = np.einsum("hd,phd->ph", from_bf16(q[t]), keys[at]) / np.sqrt(d)
                score = np.exp(np.concatenate([score, sinks[None]]).astype(np.float64))
                want[t] = np.einsum("ph,phd->hd", score[:-1] / score.sum(0), values[at])
            worst = max(worst, relative_error(got, want))
    say(f"attention with sinks, 12 cases: largest error {worst:.2%}")
    return worst < 0.01


good = [attention(), experts()]
say("OK" if all(good) else "FAIL")
sys.exit(not all(good))
