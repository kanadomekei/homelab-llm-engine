"""Reads tensors from a GGUF file with NumPy. Only the forms of weights that our models' files have."""

import re
import struct

import numpy as np

KINDS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
TYPES = {
    0: ("f32", 1, 4),
    1: ("f16", 1, 2),
    2: ("q4_0", 32, 18),
    8: ("q8_0", 32, 34),
    12: ("q4_k", 256, 144),
    13: ("q5_k", 256, 176),
    14: ("q6_k", 256, 210),
    20: ("iq4_nl", 32, 18),
    30: ("bf16", 1, 2),
    39: ("mxfp4", 32, 17),
    40: ("nvfp4", 64, 36),
}  # name, values and bytes per block


class Part:
    """One file: what it says about the model, and where its tensors are."""

    def __init__(self, path):
        self.meta, self.at = {}, {}
        with open(path, "rb") as f:
            one = lambda k: struct.unpack("<" + k, f.read(struct.calcsize(k)))[0]
            text = lambda: f.read(one("Q")).decode("utf-8", "replace")

            def value(k):
                if k == 8:
                    return text()
                if k != 9:
                    return one(KINDS[k])
                k, n = one("I"), one("Q")
                return [value(k) for _ in range(n)]

            assert f.read(4) == b"GGUF" and one("I") == 3, "not a GGUF version 3 file"
            tensors, pairs = one("Q"), one("Q")
            for _ in range(pairs):
                name = text()
                self.meta[name] = value(one("I"))
            for _ in range(tensors):
                name = text()
                shape = [one("Q") for _ in range(one("I"))][::-1]
                while len(shape) > 1 and shape[0] == 1:  # some writers fill up to four dimensions
                    shape.pop(0)
                self.at[name] = shape, one("I"), one("Q")  # rows first, as in NumPy
            step = self.meta.get("general.alignment", 32)
            base = -(-f.tell() // step) * step
        self.path, self.base = path, base
        self.data = np.memmap(path, np.uint8, "r", offset=base) if tensors else None


def parts_of(path):
    """All files of a model, of which `path` is the first: large ones come as NAME-00001-of-00003.gguf and so on."""
    found = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", str(path))
    if not found:
        return [str(path)]
    return [f"{found[1]}-{i + 1:05}-of-{found[2]}.gguf" for i in range(int(found[2]))]


class GGUF:
    def __init__(self, path):
        self.parts = [Part(p) for p in parts_of(path)]
        self.meta = self.parts[0].meta
        self.at = {name: (*at, p) for p in self.parts for name, at in p.at.items()}

    def place(self, name):
        """The number of the file that has this tensor, and its first byte there."""
        *_, at, part = self.at[name]
        return self.parts.index(part), part.base + at

    def raw(self, name):
        """The bytes of one tensor, [..., rows, bytes per row], and its type name."""
        shape, kind, at, part = self.at[name]
        kind, block, size = TYPES[kind]
        row = shape[-1] // block * size
        size = int(np.prod(shape[:-1], dtype=np.int64)) * row
        return part.data[at : at + size].reshape(*shape[:-1], row), kind

    def kind(self, name):
        """The name of its form."""
        return TYPES[self.at[name][1]][0]

    def floats(self, name):
        raw, kind = self.raw(name)
        raw = np.array(raw)
        if kind == "f32":
            return raw.view(np.float32)
        return UNPACK[kind](raw)


def split(raw):
    """Q4_0 blocks as (weights [..., rows, k / 2] in bytes, float16 scales [..., rows, k / 32]). The low halves hold the first 16 of 32 weights."""
    b = raw.reshape(*raw.shape[:-1], -1, 18)
    scales = np.ascontiguousarray(b[..., :2]).view(np.float16)[..., 0]
    return b[..., 2:].reshape(*raw.shape[:-1], -1), scales


def unpack(weights, scales):
    b = weights.reshape(*scales.shape, 16)
    w = np.concatenate([b & 15, b >> 4], -1).astype(np.float32) - 8
    return (w * scales[..., None].astype(np.float32)).reshape(*scales.shape[:-1], -1)


def pack(raw, into=None):
    """One matrix as `expert_cache.moe` and `product.linear` read it: all weights, then all scales. [rows, bytes per row] like `raw`."""
    into = np.empty_like(raw) if into is None else into
    w, s = split(raw)
    flat = into.reshape(-1)
    flat[: w.size] = w.reshape(-1)
    flat[w.size :] = np.ascontiguousarray(s).reshape(-1).view(np.uint8)
    return into


def split_8(raw):
    """Q8_0 blocks as (weights [..., k] in int8, float16 scales [..., k / 32])."""
    b = raw.reshape(*raw.shape[:-1], -1, 34)
    scales = np.ascontiguousarray(b[..., :2]).view(np.float16)[..., 0]
    return b[..., 2:].reshape(*raw.shape[:-1], -1).view(np.int8), scales


def unpack_8(raw):
    w, s = split_8(raw)
    return w.astype(np.float32) * np.repeat(s.astype(np.float32), 32, -1)


MXFP4 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.float32
)  # the 16 codes' values


def pack_mx(raw, into=None):
    """`pack` for one MXFP4 matrix: all codes, now in order with two in each byte, then all scales as float16. A block grows from 17 to 18 bytes."""
    b = raw.reshape(-1, 17)
    if into is None:
        into = np.empty((*raw.shape[:-1], raw.shape[-1] // 17 * 18), np.uint8)
    flat = into.reshape(-1)
    codes = flat[: 16 * len(b)].reshape(-1, 16)
    for half, c in (codes[:, :8], b[:, 1:] & 15), (codes[:, 8:], b[:, 1:] >> 4):
        half[:] = c[:, ::2] | c[:, 1::2] << 4
    scales = np.exp2(b[:, 0].astype(np.float32) - 128)
    small = scales.astype(np.float16)
    assert np.array_equal(small, scales) or not (codes[small != scales]).any(), "a scale does not fit float16"
    flat[16 * len(b) :] = small.view(np.uint8)
    return into


def small_scales(b):
    """What the scale bytes of NVFP4 stand for: 4 bits of exponent, 3 of fraction. Halved, as the codes' values are twice as large."""
    power, part = (b >> 3).astype(np.int32), (b & 7).astype(np.float32)
    return np.where(power > 0, np.ldexp(1 + part / 8, power - 8), np.ldexp(part, -10)).astype(np.float32)


def unpack_nv(raw):
    """NVFP4 blocks of 64 weights: a scale byte for every 16, then for each 16 their codes, the first 8 in the low halves."""
    b = raw.reshape(*raw.shape[:-1], -1, 36)
    codes = b[..., 4:].reshape(*b.shape[:-1], 4, 8)
    w = MXFP4[np.concatenate([codes & 15, codes >> 4], -1)] * small_scales(b[..., :4])[..., None]
    return w.reshape(*raw.shape[:-1], -1)


def unpack_q5(raw):
    """Q5_K: Q4_K's blocks, with the weights' fifth bits in 32 bytes before the others."""
    b = raw.reshape(*raw.shape[:-1], -1, 176)
    four = np.concatenate([b[..., :16], b[..., 48:]], -1)
    scale, less = k_scales(four)
    q = b[..., 48:].reshape(*b.shape[:-1], 4, 1, 32)
    fifth = (
        b[..., 16:48].reshape(*b.shape[:-1], 1, 1, 32) >> np.arange(8, dtype=np.uint8).reshape(4, 2, 1) & 1
    )
    q = np.concatenate([q & 15, q >> 4], -2) | fifth << 4
    q = q.reshape(*scale.shape, 32)
    return (q * scale[..., None] - less[..., None]).reshape(*raw.shape[:-1], -1)


def k_scales(b):
    """The eight scales of every Q4_K block, and the eight numbers to take away."""
    units = np.ascontiguousarray(b[..., :4]).view(np.float16).astype(np.float32)
    first, both = b[..., 4:12].reshape(*b.shape[:-1], 2, 4), b[..., 12:16]
    rest = (first >> 2 & 48) | np.stack([both & 15, both >> 4], -2)
    return np.moveaxis(np.concatenate([first & 63, rest], -1) * units[..., None], -2, 0)


def pack_nv(raw, into=None):
    """`pack` for one NVFP4 matrix: all codes in order with two in each byte, as `pack_mx`, then the scale bytes, one for every 16."""
    into = np.empty_like(raw) if into is None else into
    b, flat = raw.reshape(-1, 36), into.reshape(-1)
    codes = b[:, 4:].reshape(-1, 8)  # those of 16 weights: the first 8 in the low halves
    out = flat[: 32 * len(b)].reshape(-1, 8)
    for half, c in (out[:, :4], codes & 15), (out[:, 4:], codes >> 4):
        half[:] = c[:, ::2] | c[:, 1::2] << 4
    flat[32 * len(b) :] = b[:, :4].reshape(-1)
    return into


def pack_8(raw, kind):
    """`pack` for one matrix in 8 bits, or in another form that is brought to 8 bits: all weights, then all scales."""
    parts = split_8(raw) if kind == "q8_0" else rounded_8(UNPACK[kind](raw))
    return np.concatenate([np.ascontiguousarray(p).reshape(-1).view(np.uint8) for p in parts])


def unpack_k(raw):
    """Q4_K blocks of 256 weights: two float16 units, eight 6-bit scales and eight 6-bit numbers to take away, then the weights from 0 to 15."""
    b = raw.reshape(*raw.shape[:-1], -1, 144)
    scale, less = k_scales(b)
    q = b[..., 16:].reshape(*b.shape[:-1], 4, 1, 32)
    q = np.concatenate([q & 15, q >> 4], -2).reshape(*scale.shape, 32)
    return (q * scale[..., None] - less[..., None]).reshape(*raw.shape[:-1], -1)


def pack_k(raw, into=None):
    """`pack` for one Q4_K matrix: all weights, laid out as Q4_0's, then the first 16 bytes of every block."""
    into = np.empty_like(raw) if into is None else into
    b, flat = raw.reshape(-1, 144), into.reshape(-1)
    # 64 weights lie in 32 bytes: 32 in the low halves, the next 32 in the high ones
    w = b[:, 16:].reshape(-1, 2, 16)
    out = flat[: 128 * len(b)].reshape(-1, 2, 16)
    out[:, 0] = (w[:, 0] & 15) | w[:, 1] << 4
    out[:, 1] = w[:, 0] >> 4 | (w[:, 1] & 240)
    flat[128 * len(b) :] = b[:, :16].reshape(-1)
    return into


def unpack_q6(raw):
    """Q6_K blocks of 256 weights: their low 4 bits, their high 2 bits, a whole number as scale for every 16, and one float16 for all."""
    b = raw.reshape(*raw.shape[:-1], -1, 210)
    low, high = (
        b[..., :128].reshape(*b.shape[:-1], 2, 2, 32),
        b[..., 128:192].reshape(*b.shape[:-1], 2, 1, 32),
    )
    low = np.concatenate([low & 15, low >> 4], -2)  # 4 times 32 weights in each half of the block
    high = high >> np.array([0, 2, 4, 6], np.uint8)[:, None] & 3
    weights = (low | high << 4).astype(np.float32).reshape(*b.shape[:-1], 16, 16) - 32
    scales = np.ascontiguousarray(b[..., 192:208]).view(np.int8)[..., None]
    unit = np.ascontiguousarray(b[..., 208:]).view(np.float16).astype(np.float32)[..., None]
    return (weights * scales * unit).reshape(*raw.shape[:-1], -1)


NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)


def unpack_nl(raw):
    """IQ4_NL blocks: those of Q4_0, but the 16 codes stand for values that lie closer together near 0."""
    w, s = split(raw)
    b = w.reshape(*s.shape, 16)
    x = NL[np.concatenate([b & 15, b >> 4], -1)] * s[..., None].astype(np.float32)
    return x.reshape(*raw.shape[:-1], -1)


def unpack_bf(raw):
    return (np.ascontiguousarray(raw).view(np.uint16).astype(np.uint32) << 16).view(np.float32)


UNPACK = {
    "bf16": unpack_bf,
    "iq4_nl": unpack_nl,
    "q4_0": lambda raw: unpack(*split(raw)),
    "q8_0": unpack_8,
    "q4_k": unpack_k,
    "q5_k": unpack_q5,
    "q6_k": unpack_q6,
    "nvfp4": unpack_nv,
}  # to float32


def stacked(f, *names):
    """Matrices one above the other, as what a Linear4 (Q4_0) or a Linear8 (Q8_0) needs."""
    raw = np.concatenate([np.array(f.raw(n)[0]) for n in names])
    if f.kind(names[0]) == "q4_0":
        return {"weight": pack(raw)}
    weight, scale = split_8(raw)
    return {"weight": weight, "scale": scale}


def rounded_8(x):
    """Numbers as 8-bit weights, and a scale for every 32."""
    x = x.reshape(len(x), -1, 32)
    scale = (np.abs(x).max(-1, keepdims=True) / 127).astype(np.float16)
    whole = np.divide(x, scale, out=np.zeros_like(x), where=scale > 0)
    return np.clip(np.rint(whole), -127, 127).astype(np.int8).reshape(len(x), -1), scale[..., 0]


def to_8(f, name, rows=8192):
    """A matrix in any form as what a Linear8 needs. From fewer bits, rounding again changes next to nothing."""
    raw, kind = f.raw(name)
    if kind == "q8_0":
        return stacked(f, name)
    weights, scales = [], []
    for i in range(0, len(raw), rows):
        w, s = rounded_8(UNPACK[kind](np.array(raw[i : i + rows])))
        weights.append(w)
        scales.append(s)
    return {"weight": np.concatenate(weights), "scale": np.concatenate(scales)}


class Weights(dict):
    """A model's weights, by MAX's names. Those of a matrix are its name with .weight, and .scale if it is in 8 bits."""

    def __init__(self, file):
        super().__init__()
        self.file = file

    def floats(self, name, blk, files):
        """The small ones of a layer: {what follows on `name`: what follows on `blk` in the file}."""
        self.update({name + ours: self.file.floats(blk + theirs) for ours, theirs in files.items()})

    def matrix(self, name, *files, order=None, fill=1, times=None):
        """8-bit matrices, one above the other. `order`: of the rows. `fill`: their number becomes a multiple of it, with rows of zeros.
        `times`: what each of the matrices is multiplied by.
        """
        parts = [to_8(self.file, n) for n in files]
        for part, by in zip(parts, times or ()):
            part["scale"] = (part["scale"] * by).astype(np.float16)
        for k in "weight", "scale":
            a = np.concatenate([p[k] for p in parts])
            a = np.pad(a, ((0, -len(a) % fill), (0, 0)))
            self[f"{name}.{k}"] = a if order is None else a[order]

    def as_it_is(self, name, *files):
        """The same in the form that the file has: Q4_0 or 8 bits."""
        self.update({f"{name}.{k}": a for k, a in stacked(self.file, *files).items()})

    def norms(self, name, *files, eps, order=slice(None)):
        """The weights of the queries' and of the keys' norm, and epsilon, in one row. `order`: of each one's numbers."""
        both = [self.file.floats(n)[order] for n in files]
        self[name] = np.append(np.concatenate(both), eps).astype(np.float32)
