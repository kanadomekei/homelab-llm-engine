"""Reads weights from safetensors files and rounds them to 8 bits."""

import json
from pathlib import Path

import numpy as np

from engine.bf16 import from_bf16


class Weights:
    """Reads bfloat16 tensors from the safetensors files as uint16 arrays (NumPy has no bfloat16)."""

    def __init__(self, model):
        self.at = {}
        for f in sorted(Path(model).glob("*.safetensors")):
            with open(f, "rb") as h:
                n = int.from_bytes(h.read(8), "little")
                head = json.loads(h.read(n))
            data = np.memmap(f, np.uint8, "r", offset=8 + n)
            for name, t in head.items():
                if name != "__metadata__":
                    assert t["dtype"] == "BF16"
                    self.at[name] = data, t

    def __getitem__(self, name):
        data, t = self.at[name]
        a, b = t["data_offsets"]
        return data[a:b].view(np.uint16).reshape(t["shape"])

    def experts(self, i, c, into=None):
        """Layer i as `[experts, 2 * ffn, dim]` (gate above up) and `[experts, dim, ffn]` (down). Fills the arrays `into` if given."""
        if into is None:
            gate_up = np.empty((c.experts, 2 * c.ffn, c.dim), np.uint16)
            down = np.empty((c.experts, c.dim, c.ffn), np.uint16)
        else:
            gate_up, down = into
        for e in sorted(range(c.experts), key=str):  # the order in the file: far fewer seeks on a hard disk
            name = f"model.layers.{i}.mlp.experts.{e}."
            down[e] = self[name + "down_proj.weight"]
            gate_up[e, : c.ffn] = self[name + "gate_proj.weight"]
            gate_up[e, c.ffn :] = self[name + "up_proj.weight"]
        return gate_up, down


def to_8_bits(w, whole, scale):
    """Rounds bfloat16 rows (as uint16) to -127..127 in `whole`, with one scale per row, so that weight = whole * scale."""
    f = from_bf16(w)
    scale[:] = np.maximum(np.abs(f).max(-1), 1e-12) / 127
    whole[:] = np.rint(f / scale[:, None])


def to_8_bits_fine(w):
    """The same with one float16 scale for every 32 weights: half the rounding error for 6% more bytes. Returns (whole, scale)."""
    f = from_bf16(w).reshape(len(w), -1, 32)
    scale = (np.maximum(np.abs(f).max(-1), 1e-4) / 127).astype(np.float16)
    whole = np.clip(np.rint(f / scale[..., None].astype(np.float32)), -127, 127).astype(np.int8)
    return whole.reshape(w.shape), scale
