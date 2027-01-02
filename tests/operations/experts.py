"""The experts and their cache, and the products that are not experts."""

from types import SimpleNamespace

import numpy as np
from max.driver import Buffer, Usage
from max.dtype import DType
from max.graph import BufferType, DeviceRef, TensorType

from models.agreed import AGREED
from models.graph.operations import (
    F32,
    GPU,
    U8,
    cached_experts,
    dense,
    product,
)
from models.graph.sizes import packed
from tests.operations.common import (
    away,
    back,
    chance,
    check,
    compiled,
    empty,
    gpu,
    put,
)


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
    """Random weights of n rows as (their bytes with the scales, the same as numbers), from what shared/forms/ says."""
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


def experts(name, form, act, most, all_here=False, count=32):
    """There are `count` experts. `all_here`: every one has a slot from the beginning, as the engine does it where they fit; then those in
    RAM must not be read."""
    layers, layer, slots, dim, ffn = 2, 1, count if all_here else count * 3 // 8, 512, 256
    c = SimpleNamespace(experts=count, k=4)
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
        among = min(among, count)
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
    experts("Q4_K, only eight", "q4_k", "silu", 0.02, count=8)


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
