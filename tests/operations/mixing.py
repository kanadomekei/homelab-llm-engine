"""Inkling's mixtures, and Qwen4's choice of what to look at."""

import numpy as np
from max import functional as F
from max.graph import BufferType, TensorType

from models.graph.operations import (
    BF,
    F32,
    GPU,
    choose,
    mix_states,
    mix_tokens,
    rope_frequencies,
)
from tests.operations.common import I64, away, back, chance, check, compiled, empty, pieces, put, rms, turned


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
