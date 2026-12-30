"""Linear attention."""

import numpy as np
from max import functional as F
from max.graph import BufferType, TensorType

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
    delta,
)
from tests.operations.common import I64, away, back, chance, check, compiled, pieces, put, rms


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
