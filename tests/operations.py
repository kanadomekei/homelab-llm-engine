"""Whether our GPU operations give the right numbers in a MAX graph: each against a plain calculation with NumPy.

Usage: pixi run test-operations [NAME...]        attention distance mixing choose delta experts dense

The products alone are checked by tests/engine/test_kernels.mojo. The plain calculations are written from what the operations promise,
not from how they work, and in float64. They see a conversation as the engine reads it: in pieces, the last ones of a single token.
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace

import numpy as np
from max import functional as F
from max.driver import CPU, Accelerator, Buffer, Usage
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, TensorValue

from models.agreed import AGREED
from models.graph.operations import (
    BF,
    DELTA_HEAD,
    DELTA_HEADS,
    DELTA_IN,
    DELTA_KEYS,
    DELTA_MEMORY,
    DELTA_MIXED,
    F32,
    GPU,
    KERNELS,
    U8,
    U16,
    attend,
    cached_experts,
    choose,
    delta,
    dense,
    hold,
    mix_states,
    mix_tokens,
    product,
    rope_frequencies,
    turn,
)
from models.graph.sizes import packed

FP8 = DType.float8_e4m3fn
I64 = DType.int64
chance = np.random.default_rng(1)
gpu = Accelerator()
session = InferenceSession(devices=[gpu])
failed = 0


def check(name, off, most):
    """`off`: how far the result is from the plain one, as a part of its size."""
    global failed
    ok = off < most  # not for NaN
    failed += not ok
    print(f"  {'OK  ' if ok else 'FAIL'} {name}   {off:.5f}", flush=True)


def away(ours, right):
    return float(np.linalg.norm(ours - right) / np.linalg.norm(right))


def compiled(inputs, build):
    """The operations that `build` calls, as something to run."""
    with Graph("operations", input_types=inputs, custom_extensions=KERNELS) as graph:
        values = [v.buffer if isinstance(t, BufferType) else v.tensor for t, v in zip(inputs, graph.inputs)]
        graph.output(*(TensorValue(y) for y in build(*values)))
    return session.load(graph)


def put(a):
    """An array on the GPU, its numbers in float32. NumPy has no bfloat16: the graphs round to that."""
    a = np.ascontiguousarray(a)
    return Buffer.from_numpy(a.astype(np.float32) if a.dtype == np.float64 else a).to(gpu)


def empty(dtype, shape):
    size = dtype.size_in_bytes
    return Buffer.from_numpy(np.zeros([*shape[:-1], shape[-1] * size], np.uint8)).to(gpu).view(dtype, shape)


def back(a):
    return np.array(a.to(CPU()).to_numpy())


def pieces(sizes):
    start = 0
    for n in sizes:
        yield slice(start, start + n), put(np.array([start], np.int64))
        start += n


def rms(x, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def turned(x, freq, places):
    """RoPE: the pairs (i, i + half) of the last axis. The first axis is that of `places`."""
    a, b = np.split(x, 2, axis=-1)
    angle = (places[:, None] * freq).reshape(len(places), *[1] * (x.ndim - 2), -1)
    return np.concatenate([a * np.cos(angle) - b * np.sin(angle), b * np.cos(angle) + a * np.sin(angle)], -1)


# Attention


def attention(name, d, heads, kv_heads, *, window=0, kv=BF, scaled=True, sinks=False, biased=False, values=True, norm_values=True, sizes=(200, 40, 1, 1, 1), chosen=False, most=0.01):  # fmt: skip
    """`attention.turn` and `attention.step...` one after the other, as in a layer. `values` False: they are the keys before their norm."""
    total, share = sum(sizes), heads // kv_heads
    held = window + max(sizes) if window else total + 7
    columns = (heads + (2 if values else 1) * kv_heads) * d
    freq, size, eps = rope_frequencies(10000.0, d), 1.1 if biased else 1, 1e-6
    qkv = chance.normal(size=(total, columns))
    bias = chance.normal(size=columns) / 2 if biased else None
    weights = 1 + chance.normal(size=(2, d)) / 4
    floor = chance.normal(size=heads) if sinks else None
    words = (held + 63) // 64
    seen = chance.integers(0, 65536, (total, words), np.uint16) | 1

    extra = bias if biased else np.append(weights, eps)
    given = [
        TensorType(F32, ["tokens", columns], GPU),
        BufferType(kv, [2, held, kv_heads, d], GPU),
        TensorType(I64, [1], GPU),
        TensorType(F32, [len(extra)], GPU),
        TensorType(F32, [heads], GPU),
        TensorType(U16, ["tokens", words], GPU),
    ]

    def build(qkv, kv, start, extra, sinks_in, seen):
        how = {"bias": extra} if biased else {"norms": extra, "norm_values": norm_values}
        q = turn(F.cast(qkv, BF), kv, start, heads, freq, window, size, **how)
        more = {"seen": seen} if chosen else {"sinks": sinks_in} if sinks else {}
        return [F.cast(attend(q, kv, start, window, scaled, **more), F32)]

    model, memory = compiled(given, build), empty(kv, [2, held, kv_heads, d])
    rest = put(extra), put((floor if sinks else np.zeros(heads)))
    ours = []
    for part, start in pieces(sizes):
        ours.append(back(model.execute(put(qkv[part]), memory, start, *rest, put(seen[part]))[0]))

    x = (qkv + (bias if biased else 0)).reshape(total, -1, d)
    q, k = x[:, :heads], x[:, heads : heads + kv_heads]
    v = x[:, heads + kv_heads :] if values else k
    if not biased:
        q, k = rms(q, eps) * weights[0], rms(k, eps) * weights[1]
        v = rms(v, eps) if norm_values else v
    places = np.arange(total)
    q, k = (size * turned(a, freq, places) for a in (q, k))
    k, v = np.repeat(k, share, 1), np.repeat(v, share, 1)
    score = np.einsum("thd,phd->htp", q, k) / (np.sqrt(d) if scaled else 1)
    hidden = places[None] > places[:, None]
    if window:
        hidden |= places[None] <= places[:, None] - window
    if chosen:
        hidden |= (seen[:, places // 64] >> (places % 64 // 4)) & 1 == 0
    score = np.where(hidden, -np.inf, score)
    if sinks:
        score = np.concatenate([score, np.broadcast_to(floor[:, None, None], (heads, total, 1))], -1)
    share_of = np.exp(score - score.max(-1, keepdims=True))
    share_of /= share_of.sum(-1, keepdims=True)
    right = np.einsum("htp,phd->thd", share_of[..., :total], v)
    for (part, _), y in zip(pieces(sizes), ours):
        check(f"{name}, {len(y)} at once", away(y, right[part].reshape(y.shape)), most)


def check_attention():
    circle = {"window": 64, "sizes": (150, 30, 1, 70, 1, 1)}
    attention("as in Gemma's near layers", 256, 8, 4, scaled=False, most=0.03, **circle)
    attention("as in Gemma's far layers", 512, 8, 2, scaled=False, values=False, most=0.03)
    attention("as in gpt-oss' near layers", 64, 16, 2, sinks=True, biased=True, **circle)
    attention("as in gpt-oss' far layers", 64, 16, 2, sinks=True, biased=True)
    attention("as in Qwen and LFM", 256, 4, 2, norm_values=False)
    attention("over chosen positions", 256, 4, 2, norm_values=False, chosen=True)
    attention("a memory in 8 bits", 64, 16, 2, kv=FP8, most=0.08)
    attention("a memory in 8 bits, in a circle", 256, 8, 4, kv=FP8, most=0.08, **circle)


def attention_by_distance(name, *, window, sizes, reach=48, most=0.02):
    """`attention.hold` and `attention.step_by_distance`, as in a layer of Inkling."""
    d, heads, kv_heads, away_, total = 128, 6, 2, 16, sum(sizes)
    held = window + max(sizes) if window else total + 7
    raw = chance.normal(size=(total, heads * (d + away_)))
    keys, values = chance.normal(size=(2, total, kv_heads * d))
    sinks, table = chance.normal(size=(total, heads)), chance.normal(size=(reach, away_))
    weights = 1 + chance.normal(size=(heads, d + away_)) / 4
    limits = np.array([11, 3, 1e-6, 100, 0 if window else 0.1])
    given = [
        TensorType(F32, ["tokens", raw.shape[1]], GPU),
        *[TensorType(F32, ["tokens", kv_heads * d], GPU)] * 2,
        BufferType(BF, [2, held, kv_heads, d], GPU),
        TensorType(I64, [1], GPU),
        TensorType(F32, ["tokens", heads], GPU),
        *(TensorType(F32, a.shape, GPU) for a in (table, weights, limits)),
    ]

    def build(raw, keys, values, kv, start, sinks, table, weights, limits):
        q, asks = hold(F.cast(raw, BF), keys, values, kv, start, heads, away_, weights, limits, window)
        return [F.cast(attend(q, kv, start, window, sinks=sinks, asks=asks, table=table), F32)]

    model, memory = compiled(given, build), empty(BF, [2, held, kv_heads, d])
    rest, ours = [put(a) for a in (table, weights, limits)], []
    for part, start in pieces(sizes):
        new = [put(a[part]) for a in (raw, keys, values)]
        ours.append(back(model.execute(*new, memory, start, put(sinks[part]), *rest)[0]))

    held_in = lambda x, most: x * most / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), most)
    grown = (1 + limits[4] * np.log(np.maximum(np.arange(1, total + 1) / limits[3], 1)))[:, None, None]
    q = held_in(raw[:, : heads * d].reshape(total, heads, d) * weights[:, :d], limits[0]) * grown
    asks = held_in(raw[:, heads * d :].reshape(total, heads, away_) * weights[:, d:], limits[1]) * grown
    k = np.repeat(held_in(keys.reshape(total, kv_heads, d), limits[0]), heads // kv_heads, 1)
    v = np.repeat(rms(values.reshape(total, kv_heads, d), limits[2]), heads // kv_heads, 1)
    distance = np.arange(total)[:, None] - np.arange(total)
    score = np.einsum("thd,phd->htp", q, k) / np.sqrt(d)
    by = np.concatenate([table, np.zeros((1, away_))])[
        np.where((distance >= 0) & (distance < reach), distance, reach)
    ]
    score += np.einsum("tha,tpa->htp", asks, by)
    score = np.where((distance < 0) | (distance >= (window or total)), -np.inf, score)
    score = np.concatenate([score, sinks.T[..., None]], -1)
    share_of = np.exp(score - score.max(-1, keepdims=True))
    share_of /= share_of.sum(-1, keepdims=True)
    right = np.einsum("htp,phd->thd", share_of[..., :total], v)
    for (part, _), y in zip(pieces(sizes), ours):
        check(f"{name}, {len(y)} at once", away(y, right[part].reshape(y.shape)), most)


def check_distance():
    attention_by_distance("by distance, in a window", window=64, sizes=(150, 30, 1, 70, 1, 1))
    attention_by_distance("by distance, over everything", window=0, sizes=(200, 40, 1, 1, 1))


def check_mixing():
    """`mixing.states` and `mixing.tokens`, for Inkling."""
    dim, rank, eps, sizes = 512, 64, 1e-3, (21, 8, 4, 2, 1, 1)
    x, *others = chance.normal(size=(8, sum(sizes), dim)) * chance.uniform(0.1, 5, (8, sum(sizes), 1))
    states, bank = np.stack([rms(a, 1e-6) for a in others[:5]], 1), np.stack(others[5:], 1)
    asked, asked_bank, norm = (
        chance.normal(size=(3, dim)),
        chance.normal(size=(3, dim)),
        chance.normal(size=(3, dim)),
    )
    down = chance.normal(size=(3, rank, 2 * dim)) / 30
    gain, forget = chance.normal(size=(2, 3, dim, rank)) / 10

    def mixture(states, asked):
        score = np.exp(states @ asked / np.sqrt(dim))
        return np.einsum("ts,tsd->td", score / score.sum(1, keepdims=True), states)

    for name, with_x, controlled, asks, same in (
        ("states and x", True, False, 1, True),
        ("states without x", False, False, 1, True),
        ("states, x and a bank", True, True, 1, True),
        ("states and a bank", False, True, 1, True),
        ("states and x, three times", True, False, 3, False),
        ("states, x and a bank, three times", True, True, 3, False),
        ("states and a bank, three times the same", False, True, 3, True),
    ):

        def build(x, states, asked, norm, bank, *control):
            control = (bank, *control) if controlled else None
            made = mix_states(x, states, asked, norm, eps, with_x=with_x, control=control, asks=asks)
            return [F.cast(y, F32) for y in made]

        rows = [0] * asks if same else range(asks)
        first = 1 if same else asks
        above = [np.concatenate(a[:asks]) for a in (down, gain, forget)]
        arrays = [x, states, asked[:first], norm[:first], bank, asked_bank[:asks], *above]
        along = {0, 1, 4}  # those with a row for every token
        given = [
            TensorType(F32, ["tokens", *a.shape[1:]] if i in along else a.shape, GPU)
            for i, a in enumerate(arrays)
        ]
        model = compiled(given, build)
        all_right = []
        for i, row in enumerate(rows):
            all = np.concatenate([states, rms(x, 1e-6)[:, None]], 1) if with_x else states
            right = mixture(all, asked[row])
            if controlled:
                message = mixture(bank, asked_bank[i])
                both = np.concatenate([rms(right, 1e-6), rms(message, 1e-6)], -1) @ down[i].T
                right += np.tanh(both @ gain[i].T) * message - np.tanh(both @ forget[i].T) * right
            all_right.append(rms(right, eps) * norm[row])
        for part, _ in pieces(sizes):
            made = model.execute(*(put(a[part] if i in along else a) for i, a in enumerate(arrays)))
            off = max(away(back(y), right[part]) for y, right in zip(made, all_right, strict=True))
            check(f"{name}, {len(x[part])} at once", off, 0.003)

    past, head, at = 3, 128, 40
    for name, kind, moving in (
        ("tokens, and something added", F32, False),
        ("tokens, with their own weights", BF, True),
    ):
        more = dim // head * (past + 1) if moving else 0
        x, weight = chance.normal(size=(sum(sizes), dim + more)), chance.normal(size=(dim, past + 1))
        given = [
            TensorType(F32, ["tokens", dim + more], GPU),
            BufferType(F32, [past * (at + dim + 5)], GPU),
            TensorType(F32, weight.shape, GPU),
            TensorType(I64, [1], GPU),
            TensorType(F32, ["tokens", dim], GPU),
        ]

        def build(x, memory, weight, start, more):
            size, more = (head, None) if moving else (0, more)
            return [mix_tokens(F.cast(x, kind), memory, weight, start, at, size, more)]

        model, more = compiled(given, build), chance.normal(size=(sum(sizes), dim))
        memory = put(np.full(past * (at + dim + 5), 9.0))  # of another conversation: it must not count
        before = np.concatenate([np.zeros((past, dim)), x[:, :dim]])
        right = np.zeros((len(x), dim))
        for i in range(past + 1):
            by = weight[:, i]
            if moving:
                by = by + np.repeat(x[:, dim:].reshape(len(x), -1, past + 1)[:, :, past - i], head, 1)
            right += before[i : i + len(x)] * by
        right += 0 if moving else more
        for part, start in pieces(sizes):
            y = back(model.execute(put(x[part]), memory, put(weight), start, put(more[part]))[0])
            check(f"{name}, {len(y)} at once", away(y, right[part]), 0.005 if moving else 1e-6)
        kept = back(memory).reshape(past, -1)
        check(
            f"{name}: nothing else is touched", abs(np.delete(kept, np.s_[at : at + dim], 1) - 9).max(), 1e-9
        )


def check_choose():
    """The best blocks. Which of two almost equal ones it takes may depend on rounding, so what counts is what the chosen ones are worth."""
    d, asks, turning, budget, sizes = 128, 4, 64, 20, (300, 61, 1, 1, 1)
    total, held, eps = sum(sizes), 400, 1e-6
    x = chance.normal(size=(total, (asks + 1) * d))
    weights, freq = 1 + chance.normal(size=(2, d)) / 4, rope_frequencies(10000.0, turning)
    words = (held + 63) // 64
    given = [
        TensorType(F32, ["tokens", (asks + 1) * d], GPU),
        BufferType(BF, [2, held, 1, d], GPU),
        TensorType(F32, [2 * d + 1], GPU),
        TensorType(I64, [1], GPU),
    ]
    model = compiled(
        given, lambda x, memory, extra, start: [choose(F.cast(x, BF), memory, extra, freq, start, budget)]
    )
    memory, extra = empty(BF, [2, held, 1, d]), put(np.append(weights, eps))
    ours = np.concatenate([back(model.execute(put(x[p]), memory, extra, at)[0]) for p, at in pieces(sizes)])
    assert ours.shape == (total, words)

    def first_turned(a, places):
        return np.concatenate([turned(a[..., :turning], freq, places), a[..., turning:]], -1)

    x = x.reshape(total, asks + 1, d)
    q = first_turned(rms(x[:, :asks], eps) * weights[0], np.arange(total))
    whole = total // 4
    key = x[: 4 * whole, asks].reshape(whole, 4, d).mean(1)
    key = first_turned(rms(key, eps) * weights[1], 4 * np.arange(whole))
    worth = np.maximum(np.einsum("tad,bd->tab", q, key), 0).sum(1)
    count, lost = 0, 0.0
    for t in range(total):
        there = (t + 1) // 4
        seen = (ours[t, np.arange(held // 4) // 16] >> (np.arange(held // 4) % 16)) & 1 == 1
        count += not seen[there : (t + 4) // 4].all()  # its own block, whole or not
        if there <= budget:
            count += not seen[:there].all()
            continue
        count += seen[:there].sum() != budget
        best = np.sort(worth[t, :there])[::-1][:budget]
        lost = max(lost, (best.sum() - worth[t, :there][seen[:there]].sum()) / best.sum())
    check("as many blocks as it should, and always the last tokens", count, 1)
    check("the best ones", lost, 0.002)


# Linear attention


def check_delta():
    sizes, eps, heads, d = (90, 2, 1, 1, 17), 1e-6, DELTA_HEADS, DELTA_HEAD
    total = sum(sizes)
    x = chance.normal(size=(total, DELTA_IN))
    mix = chance.normal(size=(4, DELTA_MIXED))
    rate, bias = chance.uniform(0.01, 0.5, heads), chance.normal(size=heads)
    weights = 1 + chance.normal(size=d) / 4
    given = [
        TensorType(F32, ["tokens", DELTA_IN], GPU),
        BufferType(F32, [DELTA_MEMORY], GPU),
        TensorType(F32, [4, DELTA_MIXED], GPU),
        TensorType(F32, [2 * heads + d + 1], GPU),
        TensorType(I64, [1], GPU),
    ]
    settings = put(mix), put(np.concatenate([rate, bias, weights, [eps]]))

    def silu(a):
        return a / (1 + np.exp(-a))

    before = np.concatenate([np.zeros((3, DELTA_MIXED)), x[:, :DELTA_MIXED]])
    mixed = silu(sum(before[i : i + total] * mix[i] for i in range(4))).reshape(total, -1, d)
    q, k, v = np.split(mixed, [DELTA_KEYS, 2 * DELTA_KEYS], axis=1)
    q, k = (
        np.tile(a / np.sqrt((a * a).sum(-1, keepdims=True) + 1e-6), (1, heads // DELTA_KEYS, 1))
        for a in (q, k)
    )
    q = q / np.sqrt(d)
    gate = x[:, DELTA_MIXED : DELTA_MIXED + heads * d].reshape(total, heads, d)
    beta, decay = np.split(x[:, DELTA_MIXED + heads * d :], 2, axis=1)
    beta, decay = 1 / (1 + np.exp(-beta)), np.exp(-rate * np.log1p(np.exp(decay + bias)))
    s, said = np.zeros((heads, d, d)), np.zeros((total, heads, d))
    for t in range(total):
        s *= decay[t, :, None, None]
        new = beta[t, :, None] * (v[t] - np.einsum("hvk,hk->hv", s, k[t]))
        s += new[:, :, None] * k[t][:, None, :]
        said[t] = np.einsum("hvk,hk->hv", s, q[t])
    for sigmoid in False, True:
        right = rms(said, eps) * weights * (1 / (1 + np.exp(-gate)) if sigmoid else silu(gate))
        model = compiled(
            given, lambda x, *a, sigmoid=sigmoid: [F.cast(delta(F.cast(x, BF), *a, sigmoid=sigmoid), F32)]
        )
        # what an earlier conversation has left there must not matter at the beginning
        memory = put(np.full(DELTA_MEMORY, 7, np.float32))
        for part, start in pieces(sizes):
            y = back(model.execute(put(x[part]), memory, *settings, start)[0])
            name = f"with {'a sigmoid' if sigmoid else 'SiLU'}, {len(y)} at once"
            check(name, away(y, right[part].reshape(len(y), -1)), 0.01)


# Experts


def activated(act, gate, up):
    if act == "silu":
        return gate / (1 + np.exp(-gate)) * up
    if act == "gelu":
        return 0.5 * gate * (1 + np.tanh(np.sqrt(2 / np.pi) * (gate + 0.044715 * gate**3))) * up
    if act == "situ":
        return 4 * np.tanh(gate / 4) / (1 + np.exp(-gate)) * 25 * np.tanh(up / 25)
    gate = np.minimum(gate, 7)
    return gate / (1 + np.exp(-1.702 * gate)) * (np.clip(up, -7, 7) + 1)


def random_matrix(form, n, k):
    """Random weights of n rows as (their bytes with the scales, the same as numbers), from what kernels/products/weights.mojo says."""
    codes = chance.integers(0, 256, (n, k // 32, 16), np.uint8)
    if form == "q8_0":
        number = chance.integers(-127, 128, (n, k), np.int8)
        scales = (chance.uniform(0.5, 1, (n, k // 32)) / 700).astype(np.float16)
        return number.tobytes() + scales.tobytes(), number * np.repeat(scales.astype(np.float64), 32, 1)
    if form in ("mxfp4", "nvfp4"):
        order = np.stack([codes & 15, codes >> 4], -1).reshape(n, k)
        sizes = np.array([0, 1, 2, 3, 4, 6, 8, 12])
        number = np.where(order < 8, 1, -1) * sizes[order & 7]
    else:
        number = np.concatenate([codes & 15, codes >> 4], -1).reshape(n, k).astype(np.int64)
    if form == "nvfp4":  # a byte of scale for every 16: 4 bits of exponent, 3 of fraction
        scales = chance.integers(3 * 8, 5 * 8, (n, k // 16), np.uint8)
        by = np.ldexp(1 + (scales & 7) / 8, (scales >> 3).astype(int) - 8)
        return codes.tobytes() + scales.tobytes(), number * np.repeat(by, 16, 1)
    if form != "q4_k":
        scales = (chance.uniform(0.5, 1, (n, k // 32)) / 40).astype(np.float16)
        number = (number - 8 if form == "q4_0" else number) * np.repeat(scales.astype(np.float64), 32, 1)
        return codes.tobytes() + scales.tobytes(), number
    # Q4_K: for every 256 weights two units, and for each of their 8 groups a scale and a "less" of 6 bits, packed as in GGUF
    units = (chance.uniform(0.5, 1, (n, k // 256, 2)) / [700, 90]).astype(np.float16)
    scale, less = chance.integers(20, 64, (2, n, k // 256, 8), np.uint8)
    blocks = np.zeros((n, k // 256, 16), np.uint8)
    blocks[..., :4] = np.frombuffer(units.tobytes(), np.uint8).reshape(n, k // 256, 4)
    blocks[..., 4:8] = scale[..., :4] | (scale[..., 4:] >> 4) << 6
    blocks[..., 8:12] = less[..., :4] | (less[..., 4:] >> 4) << 6
    blocks[..., 12:] = scale[..., 4:] & 15 | (less[..., 4:] & 15) << 4
    by = (scale * units[..., :1].astype(np.float64)).reshape(n, -1)
    taken = (less * units[..., 1:].astype(np.float64)).reshape(n, -1)
    return codes.tobytes() + blocks.tobytes(), number * np.repeat(by, 32, 1) - np.repeat(taken, 32, 1)


class Slots:
    """What the cache should do: keep every expert in use, and give up those that are worth least. An expert's worth is how many tokens have
    used it, but every token takes 2% off what the ones before it count."""

    FADE = 0.98

    def __init__(self, slots, experts):
        self.owner, self.worth = np.full(slots, -1), np.ones(experts)
        self.tokens = self.needed = self.missed = 0

    def use(self, index, passes):
        """`passes`: as the CPU does not know how many experts are in use, it sends as many as there could need."""
        tokens, experts = len(index), len(self.worth)
        uses = np.bincount(index.ravel(), minlength=experts)
        self.worth = self.worth * self.FADE**tokens + uses / tokens * sum(self.FADE**i for i in range(tokens))
        self.tokens += tokens
        waiting = np.flatnonzero(uses).tolist()
        self.needed += len(waiting)
        for _ in range(passes):
            here = [e for e in waiting if e in self.owner]
            worth = np.where(self.owner < 0, -1, self.worth[self.owner])
            free = sorted(np.flatnonzero(~np.isin(self.owner, here)), key=lambda s: (worth[s], s))
            new = [e for e in waiting if e not in here][: len(free)]
            for slot, e in zip(free, new):
                self.owner[slot] = e
            self.missed += len(new)
            waiting = [e for e in waiting if e not in here and e not in new]
        assert not waiting


def experts(name, form, act, most, all_here=False):
    """`all_here`: every expert has a slot from the beginning, as the engine does it where they fit; then those in RAM must not be read."""
    layers, layer, slots, dim, ffn = 2, 1, 32 if all_here else 12, 512, 256
    c = SimpleNamespace(experts=32, k=4)
    shapes, per = ((2 * ffn, dim), (dim, ffn)), 17 if form == "q8_0" else 9
    hosts, plain = [], []
    for n, k in shapes:
        made = [random_matrix(form, n, k) for _ in range(c.experts)]
        host = Buffer(U8, [c.experts, n, k * per // 16], device=gpu, usage=Usage.STAGING)
        for i, (raw, _) in enumerate(made):
            host.to_numpy()[i] = np.frombuffer(raw, np.uint8).reshape(n, -1)
        hosts.append(host)
        plain.append(np.stack([number for _, number in made]))
    with_bias = form == "mxfp4"
    biases = [chance.normal(size=(c.experts, n)) / 4 if with_bias else np.zeros((1, 1)) for n, _ in shapes]
    if form == "nvfp4":  # a number for each expert
        biases = [chance.uniform(0.5, 2, (c.experts, 1)) for _ in shapes]
        plain = [p * b[..., None] for p, b in zip(plain, biases)]
    pools = [empty(U8, [slots, n, k * per // 16]) for n, k in shapes]
    state = put(np.zeros((layers, AGREED["cache_state"]), np.int32))
    if all_here:
        pools = [put(np.array(h.to_numpy())) for h in hosts]
        full = np.zeros(state.shape, np.int32)
        full[:, : c.experts] = np.arange(c.experts) + 1
        state = put(full)
        for h in hosts:
            h.to_numpy()[:] = 0
    given = [
        TensorType(F32, ["tokens", dim], GPU),
        TensorType(F32, ["tokens", c.k], GPU),
        TensorType(DType.int32, ["tokens", c.k], GPU),
        BufferType(DType.int32, state.shape, GPU),
        *(BufferType(U8, p.shape, GPU) for p in pools),
        *(TensorType(U8, h.shape, DeviceRef.CPU()) for h in hosts),
        *(TensorType(F32, b.shape, GPU) for b in biases),
    ]

    def build(x, weight, index, state, *rest):
        two, how = (rest[:2], rest[2:4], rest[4:]), {"act": act, "form": form, "out": F32}
        return [cached_experts(x, weight, index, state, layer, *two, **how)]

    model, should = compiled(given, build), Slots(slots, c.experts)
    standing = [state, *pools, *hosts, *(put(b) for b in biases)]
    # few experts, more than there are slots, and one token after the other with experts here, missing, and given up
    for tokens, among in (3, 9), (150, 32), (40, 10), *[(1, 32)] * 6, (2, 32), (70, 32):
        x, weight = chance.normal(size=(tokens, dim)), chance.uniform(size=(tokens, c.k))
        index = np.stack([chance.permutation(among)[: c.k] for _ in range(tokens)]).astype(np.int32)
        y = back(model.execute(put(x), put(weight), put(index), *standing)[0])
        right = np.zeros((tokens, dim))
        for e in np.unique(index):
            row, column = np.nonzero(index == e)
            h = x[row] @ plain[0][e].T + (biases[0][e] if with_bias else 0)
            z = activated(act, *np.split(h, 2, -1)) @ plain[1][e].T + (biases[1][e] if with_bias else 0)
            right[row] += z * weight[row, column][:, None]
        should.use(index, -(-min(c.experts, index.size) // slots))
        check(f"{name}, {tokens} tokens with {len(np.unique(index))} experts", away(y, right), most)
    rows = back(state)
    if all_here:
        check(f"{name}: none was copied", float(rows[:, 2 * 256 + 3].sum()), 1)
        return
    n = 256  # shared/cache_state.mojo: owners, worths, tokens, misses of the last call, needed, missed
    ours = rows[layer]
    same = (ours[:slots] - 1 == should.owner).all()
    same &= (ours[2 * n], ours[2 * n + 2], ours[2 * n + 3]) == (should.tokens, should.needed, should.missed)
    check(f"{name}: the slots hold the experts they should", 0 if same else 1, 1)
    worth = ours[n : n + c.experts].view(np.float32) + np.log2(should.FADE) * should.tokens
    check(f"{name}: and what they are worth", np.abs(worth - np.log2(should.worth)).max(), 1e-3)
    held = all(
        (back(p)[s] == h.to_numpy()[e]).all()
        for p, h in zip(pools, hosts)
        for s, e in enumerate(should.owner)
    )
    check(f"{name}: and all of their weights", 0 if held else 1, 1)
    check(f"{name}: another layer's row stays", float(np.abs(rows[0]).sum()), 1)


def check_experts():
    experts("Q4_0 with GELU, as Gemma", "q4_0", "gelu", 0.02)
    experts("MXFP4, as gpt-oss", "mxfp4", "clamped", 0.02)
    experts("Q4_K with SiLU, as Qwen", "q4_k", "silu", 0.02)
    experts("NVFP4 with SiTU, as Inkling", "nvfp4", "situ", 0.02)
    experts("8 bits with SiTU, as Inkling's last layers", "q8_0", "situ", 0.02)
    experts("Q4_K, all in VRAM", "q4_k", "silu", 0.02, all_here=True)


def check_dense():
    """The products that are not experts: `product.linear`, and `product.dense`."""
    dim, ffn = 512, 768

    def matrix(form, n, k):
        raw, numbers = random_matrix(form, n, k)
        return put(np.frombuffer(raw, np.uint8).reshape(packed(n, k, form))), numbers

    for form in "q4_0", "q4_k", "q8_0":
        given = [TensorType(F32, ["tokens", dim], GPU), TensorType(U8, packed(2 * ffn, dim, form), GPU)]
        model = compiled(given, lambda x, a, form=form: [product(x, a, form, F32)])
        there, numbers = matrix(form, 2 * ffn, dim)
        for tokens in 1, 2, 33, 200:
            x = chance.normal(size=(tokens, dim))
            y = back(model.execute(put(x), there)[0])
            check(f"one matrix in {form}, {tokens} at once", away(y, x @ numbers.T), 0.02)
    for form, act in ("q4_0", "silu"), ("q4_0", "gelu"), ("q8_0", "silu"):
        up, down = matrix(form, 2 * ffn, dim), matrix(form, dim, ffn)
        given = [
            TensorType(F32, ["tokens", dim], GPU),
            *(TensorType(U8, m[0].shape, GPU) for m in (up, down)),
        ]
        model = compiled(given, lambda x, a, b, act=act, form=form: [dense(x, a, b, act, form)])
        for tokens in 1, 2, 33, 200:
            x = chance.normal(size=(tokens, dim))
            y = back(model.execute(put(x), up[0], down[0])[0])
            right = activated(act, *np.split(x @ up[1].T, 2, -1)) @ down[1].T
            check(f"{act} in {form}, {tokens} at once", away(y, right), 0.02)


CHECKS = {
    "attention": check_attention,
    "distance": check_distance,
    "mixing": check_mixing,
    "choose": check_choose,
    "delta": check_delta,
    "experts": check_experts,
    "dense": check_dense,
}
if len(sys.argv) == 2:
    CHECKS[sys.argv[1]]()
else:  # each in a process of its own, a few at once: compiling the graphs takes the most time
    names = sys.argv[1:] or [*CHECKS]
    with ThreadPoolExecutor(3) as some:
        run = partial(subprocess.run, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for name, done in zip(names, some.map(lambda name: run([sys.executable, __file__, name]), names)):
            print(f"== {name}\n{done.stdout}", end="", flush=True)
            failed += done.returncode != 0
    print("FAIL" if failed else "OK")
sys.exit(bool(failed))
