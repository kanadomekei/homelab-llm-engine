"""The operations of ordinary attention: `turn`, `attend` and `hold`."""

import numpy as np
from max import functional as F
from max.graph import BufferType, TensorType

from models.graph.operations import (
    BF,
    F32,
    GPU,
    U16,
    attend,
    hold,
    rope_frequencies,
    turn,
)
from tests.operations.common import (
    FP8,
    I64,
    away,
    back,
    chance,
    check,
    compiled,
    empty,
    pieces,
    put,
    rms,
    turned,
)


def attention(name, d, heads, kv_heads, *, window=0, kv=BF, scaled=True, sinks=False, biased=False, values=True, norm_values=True, sizes=(200, 40, 1, 2, 4, 1, 3, 8), chosen=False, most=0.01):  # fmt: skip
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
    circle = {"window": 64, "sizes": (150, 30, 1, 2, 70, 4, 1, 3, 8)}
    attention("as in Gemma's near layers", 256, 8, 4, scaled=False, most=0.03, **circle)
    attention("as in Gemma's far layers", 512, 8, 2, scaled=False, values=False, most=0.04)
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
    attention_by_distance("by distance, in a window", window=64, sizes=(150, 30, 1, 2, 70, 4, 1, 3, 8))
    attention_by_distance("by distance, over everything", window=0, sizes=(200, 40, 1, 2, 4, 1, 3, 8))
