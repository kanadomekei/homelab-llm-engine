"""Checks the attention kernel and 8-bit product against NumPy, then times 16 layers of attention built in three ways.

Random weights, one layer's worth shared by all layers: about 100 MB of VRAM plus the caches. Usage: attention.py MODEL [rounds]
"""

import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np
from max.driver import Buffer
from max.dtype import DType
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

from engine.bf16 import from_bf16, to_bf16
from engine.engine import Runtime, to_host
from engine.layers import (
    BF,
    F16,
    F32,
    GPU,
    I8,
    KERNELS,
    attend,
    linear,
    linear_8,
    rms_norm,
    rope_frequencies,
    turn,
)
from engine.models.olmoe import Config, attention, attention_8, layer_shapes, new_kv, rest_types
from support.checks import relative_error

LEN = 512
NAN = 0x7FC0  # as bfloat16
START = TensorType(DType.int64, [], DeviceRef.CPU())
r = Runtime()
c = Config(sys.argv[1])
rng = np.random.default_rng(0)


def say(*a):
    print(*a, flush=True)


def number(v):
    return Buffer.from_numpy(np.array(v, np.int64))


def graph_of(name, types, build):
    with Graph(name, custom_extensions=KERNELS, input_types=types) as g:
        g.output(build(*g.inputs))
    return g


def check_attention(cases, heads, kv_heads, d, positions, window, scaled, spread, held=None):
    """One kind of attention: its largest error against NumPy. Positions it must not read hold NaN, which would show.

    `held`: the memory has room for so many positions only, and goes round.
    """
    held = held or positions
    types = [
        TensorType(BF, ["tokens", heads, d], GPU),
        BufferType(BF, [2, held, kv_heads, d], GPU),
        START,
    ]
    build = lambda q, kv, start: attend(q.tensor, kv.buffer, start.tensor, window, scaled=scaled)
    model = r.load(graph_of("attend", types, build))
    worst = 0
    for start, n in cases:
        q = to_bf16(rng.standard_normal((n, heads, d)) * spread)
        kv = to_bf16(rng.standard_normal((2, positions, kv_heads, d)))
        kv[:, start + n :] = NAN
        if window:
            kv[:, : max(0, start + 1 - window)] = NAN
        memory = np.full((2, held, kv_heads, d), NAN, np.uint16)
        for p in range(start + n):
            if held == positions or not np.isnan(from_bf16(kv[0, p, 0, :1]))[0]:
                memory[:, p % held] = kv[:, p]
        got = to_host(model.execute(r.put_bf16(q), r.put_bf16(memory), number(start))[0])

        queries = from_bf16(q).astype(np.float64)
        keys, values = np.repeat(from_bf16(kv).astype(np.float64), heads // kv_heads, 2)
        want = np.zeros(got.shape)
        for t in range(n):
            end = start + t + 1
            seen = slice(max(0, end - window) if window else 0, end)
            s = np.einsum("hd,phd->hp", queries[t], keys[seen]) / (d**0.5 if scaled else 1)
            s = np.exp(s - s.max(1, keepdims=True))
            want[t] = np.einsum("hp,phd->hd", s / s.sum(1, keepdims=True), values[seen])
        error = relative_error(got, want)
        assert error < 4e-3, (heads, kv_heads, d, window, start, n, error)
        worst = max(worst, error)
    return worst


def check_turn(heads, kv_heads, d, same, normed, circle, norm_values=True):
    """Queries, keys and values as the attention gets them: with a bias, or with norms (and then perhaps values made from the keys)."""
    columns, held, eps, worst = (heads + (1 if same else 2) * kv_heads) * d, 100, 1e-6, 0
    freq, size = rope_frequencies(10000.0, d), 1.0 if normed else 1.3
    types = [
        TensorType(BF, ["tokens", columns], GPU),
        BufferType(BF, [2, held, kv_heads, d], GPU),
        TensorType(F32, [2 * d + 1 if normed else columns], GPU),
        START,
    ]

    def build(x, kv, extra, start):
        kind = {"norms" if normed else "bias": extra.tensor}
        return turn(
            x.tensor, kv.buffer, start.tensor, heads, freq, 60 * circle, size, **kind, norm_values=norm_values
        )

    model = r.load(graph_of("turn", types, build))
    for start, n in (0, 1), (0, 40), (57, 1), (60, 40), *([(990, 25)] if circle else []):
        x = to_bf16(rng.standard_normal((n, columns)))
        extra = rng.standard_normal(2 * d + 1 if normed else columns).astype(np.float32)
        extra[-1] = eps if normed else extra[-1]
        kv = r.put_bf16(np.full((2, held, kv_heads, d), NAN, np.uint16))
        got = [to_host(model.execute(r.put_bf16(x), kv, r.put(extra), number(start))[0])]
        memory, at = to_host(kv), np.arange(start, start + n)
        got += [memory[i, at % held] for i in range(2)]
        assert np.isnan(memory).sum() == 2 * (held - n) * kv_heads * d, "written elsewhere"

        a = from_bf16(x).astype(np.float64)
        a = (a if normed else a + extra).reshape(n, -1, d)
        plain = a
        if normed:
            a = a / np.sqrt((a**2).mean(-1, keepdims=True) + eps)
        q, k = a[:, :heads], a[:, heads : heads + kv_heads]
        v = k if same else (a if norm_values else plain)[:, heads + kv_heads :]
        if normed:
            q, k = q * extra[:d], k * extra[d : 2 * d]
        angle = np.exp(1j * at[:, None, None] * freq)
        for one, want in zip(got, (q, k, v)):
            if want is not v:
                z = (want[..., : d // 2] + 1j * want[..., d // 2 :]) * angle * size
                want = np.concatenate([z.real, z.imag], -1)
            worst = max(worst, relative_error(one, want))
    assert worst < 4e-3, (heads, kv_heads, d, same, normed, circle, worst)
    return worst


def check_product():
    for out, n in ((c.dim, 1), (3 * c.dim, 8), (4096, 3), (4096, 21)):
        w, x = rng.integers(-127, 128, (out, c.dim), np.int8), to_bf16(rng.standard_normal((n, c.dim)))
        scale = rng.uniform(1e-4, 3e-4, (out, c.dim // 32)).astype(np.float16)
        types = [
            TensorType(BF, x.shape, GPU),
            TensorType(I8, w.shape, GPU),
            TensorType(F16, scale.shape, GPU),
        ]
        model = r.load(graph_of("linear_8", types, lambda *a: linear_8(*(t.tensor for t in a))))
        got = to_host(model.execute(r.put_bf16(x), r.put(w), r.put(scale))[0])
        want = from_bf16(x).astype(np.float64) @ (w * np.repeat(scale.astype(np.float64), 32, 1)).T
        error = relative_error(got, want)
        assert error < (4e-3 if n == 1 else 2e-2), (
            out,
            n,
            error,
        )  # for many tokens the inputs are rounded to 8 bits


cases = [
    (0, 1),
    (0, 8),
    (5, 1),
    (63, 1),
    (64, 3),
    (255, 2),
    (300, 8),
    (504, 8),
    (511, 1),
    (0, 300),
    (250, 13),
]
worst = check_attention(cases, c.heads, c.heads, c.head_dim, LEN, window=0, scaled=True, spread=1.5)
say(f"right for {len(cases)} cases, largest error {worst:.2%} (bf16 itself rounds by up to 0.4%)")
# Gemma 4's two kinds: neighbouring heads share keys, no scaling, one sees only a window
cases = [(0, 1), (3, 8), (1019, 8), (1024, 1), (1500, 3), (2040, 8), (0, 600), (900, 300)]
worst = max(
    check_attention(cases, 16, kv_heads, d, 2048, window, scaled=False, spread=0.1)
    for kv_heads, d, window in ((8, 256, 1024), (2, 512, 0))
)
say(f"right for {2 * len(cases)} cases with shared keys and a window, largest error {worst:.2%}")
worst = max(
    check_attention(
        [(0, 1), (100, 700), (1500, 1), (1900, 90), (1300, 740)], 8, 2, d, 2048, 256, True, 1, 1000
    )
    for d in (64, 256)
)
say(f"right for 10 cases with a memory that goes round, largest error {worst:.2%}")
kinds = (64, 8, 64, False, False, True), (16, 8, 256, False, True, True), (16, 2, 512, True, True, False)
kinds += ((16, 2, 256, False, True, False, False),)
say(
    f"queries, keys and values right for {len(kinds)} models, largest error {max(check_turn(*k) for k in kinds):.2%}"
)
check_product()
say("8-bit product right for 4 shapes")

rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 40
if not rounds:
    sys.exit()


# The time of 16 layers, each way with the same random weights in every layer
full = {k: (BF, s) for k, s in layer_shapes(c).items() if k.startswith(("self", "input"))}
low = {k: v for k, v in rest_types(c, 8).items() if k.startswith(("input", "self", "q", "o"))}
KINDS = {"projections": full, "standard": full, "kernel": full, "8 bits": low}


def some(name, dtype, shape):
    if dtype == I8:
        return r.put(rng.integers(-127, 128, shape, np.int8))
    if dtype == F16:
        return r.put(np.full(shape, 0.00027, np.float16))
    return r.put_bf16(to_bf16(rng.normal(0, 0.02, shape) if name.endswith("proj") else np.ones(shape)))


def three_products(y, w):
    q, k, v = (linear(y, w[f"self_attn.{m}_proj"]) for m in "qkv")
    return q + k + v


def attention_graph(kind):
    types = KINDS[kind]
    inputs = [
        TensorType(BF, ["tokens", c.dim], GPU),
        START,
        *(TensorType(t, s, GPU) for t, s in types.values()),
        *[BufferType(BF, [2, LEN, c.heads, c.head_dim], GPU)] * c.layers,
    ]

    def build(x, start, *rest):
        x, start = x.tensor, start.tensor
        w = {k: v.tensor for k, v in zip(types, rest)}
        n = x.shape[0]
        count = ops.range(0, ops.shape_to_tensor([n])[0], 1, out_dim=n, dtype=DType.int64, device=GPU)
        pos = count + start.to(GPU)
        for kv in rest[len(types) :]:
            y = rms_norm(x, w["input_layernorm"], c.eps)
            if kind == "projections":
                x = x + linear(three_products(y, w), w["self_attn.o_proj"])
            elif kind == "8 bits":
                x = x + attention_8(y, w, kv.buffer, start, pos, c)
            else:
                own = attend if kind == "kernel" else None
                x = x + attention(y, w, kv.buffer, start, pos, LEN, c, own)
        return ops.argmax(x[-1, :], axis=-1)

    return graph_of("time_" + kind.replace(" ", "_"), inputs, build)


models = {kind: r.load(attention_graph(kind)) for kind in KINDS}
weights = {id(t): [some(k, *v) for k, v in t.items()] for t in (full, low)}
memories = [new_kv(r, c, LEN) for _ in range(c.layers)]
x = r.put_bf16(to_bf16(rng.standard_normal((1, c.dim))))


def milliseconds(kind, at):
    ms = []
    for i in range(24):
        t = time.perf_counter()
        to_host(models[kind].execute(x, number(at + i), *weights[id(KINDS[kind])], *memories)[0])
        ms.append((time.perf_counter() - t) * 1e3)
    return np.median(ms[4:])


say("built")
for at in (30, 200, 480):
    ms = {kind: [] for kind in KINDS}
    for _ in range(rounds):
        for kind in rng.permutation(list(KINDS)):
            ms[kind].append(milliseconds(kind, at))
    each = "  ".join(f"{kind} {np.median(v):.2f} ms" for kind, v in ms.items())
    saved = np.median(np.array(ms["standard"]) - ms["kernel"])
    say(f"position {at:3d}: {each}   saved {saved:.2f} ms a token")
