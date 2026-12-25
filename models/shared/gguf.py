"""Reads tensors from a GGUF file with NumPy. Only the forms of weights that our models' files have."""

import mmap
import os
import struct

import numpy as np

KINDS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
TYPES = {
    0: ("f32", 1, 4),
    1: ("f16", 1, 2),
    2: ("q4_0", 32, 18),
    8: ("q8_0", 32, 34),
    12: ("q4_k", 256, 144),
    30: ("bf16", 1, 2),
    39: ("mxfp4", 32, 17),
}  # name, values and bytes per block


class GGUF:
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
                self.at[name] = shape, one("I"), one("Q")  # rows first, as in NumPy
            step = self.meta.get("general.alignment", 32)
            base = -(-f.tell() // step) * step
        self.path, self.base = path, base
        self.data = np.memmap(path, np.uint8, "r", offset=base)

    def raw(self, name):
        """The bytes of one tensor, [..., rows, bytes per row], and its type name."""
        shape, kind, at = self.at[name]
        kind, block, size = TYPES[kind]
        row = shape[-1] // block * size
        size = int(np.prod(shape[:-1], dtype=np.int64)) * row
        return self.data[at : at + size].reshape(*shape[:-1], row), kind

    def done_with(self, name):
        """Lets go of what the system keeps in RAM of a tensor that has been copied, so that a large file does not take the room twice."""
        shape, kind, at = self.at[name]
        _, block, size = TYPES[kind]
        first = (self.base + at) // mmap.PAGESIZE * mmap.PAGESIZE
        length = self.base + at + int(np.prod(shape, dtype=np.int64)) // block * size - first
        whole = self.data._mmap  # it begins at the last multiple of ALLOCATIONGRANULARITY before `base`
        begin = self.base // mmap.ALLOCATIONGRANULARITY * mmap.ALLOCATIONGRANULARITY
        whole.madvise(mmap.MADV_DONTNEED, max(first - begin, 0), length)
        with open(self.path, "rb") as f:
            os.posix_fadvise(f.fileno(), first, length, os.POSIX_FADV_DONTNEED)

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
    """One matrix as `expert_cache.moe` and `expert_cache.linear` read it: all weights, then all scales. [rows, bytes per row] like `raw`."""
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


def unpack_mx(raw):
    """MXFP4 blocks: a byte e for the scale 2 ** (e - 128), then codes in the order of Q4_0."""
    b = raw.reshape(*raw.shape[:-1], -1, 17)
    codes = np.concatenate([b[..., 1:] & 15, b[..., 1:] >> 4], -1)
    return (MXFP4[codes] * np.exp2(b[..., :1].astype(np.float32) - 128)).reshape(*raw.shape[:-1], -1)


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


def unpack_k(raw):
    """Q4_K blocks of 256 weights: two float16 units, eight 6-bit scales and eight 6-bit numbers to take away, then the weights from 0 to 15."""
    b = raw.reshape(*raw.shape[:-1], -1, 144)
    units = np.ascontiguousarray(b[..., :4]).view(np.float16).astype(np.float32)
    first, both = b[..., 4:12].reshape(*b.shape[:-1], 2, 4), b[..., 12:16]
    rest = (first >> 2 & 48) | np.stack([both & 15, both >> 4], -2)
    scale, less = np.moveaxis(np.concatenate([first & 63, rest], -1) * units[..., None], -2, 0)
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


UNPACK = {"q4_0": lambda raw: unpack(*split(raw)), "q8_0": unpack_8, "q4_k": unpack_k}  # to float32
