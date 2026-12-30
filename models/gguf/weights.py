"""A model's weights from its file, by the names and in the forms that our parts want."""

import numpy as np

from models.gguf.forms import UNPACK, pack, rounded_8, split_8


def stacked(f, *names):
    """Matrices one above the other, packed: all weights, then all scales."""
    kinds = {f.kind(n) for n in names}
    if len(kinds) > 1 or not kinds <= {"q4_0", "q8_0"}:
        raise SystemExit(
            f"{' and '.join(names)} should all be in q4_0 or all in q8_0, not in {', '.join(sorted(kinds))}"
        )
    raw = np.concatenate([np.array(f.raw(n)[0]) for n in names])
    return pack(raw) if f.kind(names[0]) == "q4_0" else joined(*split_8(raw))


def joined(weights, scales):
    """8-bit weights and their scales as one matrix, [rows, bytes]: all weights, then all scales."""
    flat = [np.ascontiguousarray(a).reshape(-1).view(np.uint8) for a in (weights, scales)]
    return np.concatenate(flat).reshape(len(weights), -1)


def to_8(f, name, rows=8192):
    """A matrix in any form as 8-bit weights and their scales. From fewer bits, rounding again changes next to nothing."""
    raw, kind = f.raw(name)
    if kind == "q8_0":
        return split_8(np.array(raw))
    weights, scales = [], []
    for i in range(0, len(raw), rows):
        w, s = rounded_8(UNPACK[kind](np.array(raw[i : i + rows])))
        weights.append(w)
        scales.append(s)
    return np.concatenate(weights), np.concatenate(scales)


class Weights(dict):
    """A model's weights, by MAX's names. That of a matrix is its name with .weight."""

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
        for i, by in enumerate(times or ()):
            parts[i] = parts[i][0], (parts[i][1] * by).astype(np.float16)
        both = []
        for some in zip(*parts):  # the weights, then the scales
            a = np.concatenate(some)
            a = np.pad(a, ((0, -len(a) % fill), (0, 0)))
            both.append(a if order is None else a[order])
        self[f"{name}.weight"] = joined(*both)

    def dense(self, name, gate_up, down, as_it_is=False):
        """The two matrices of a `Dense`. `gate_up`: the names of the gate's matrix and of the one beside it."""
        for ours, files in ("gate_up", gate_up), ("down", (down,)):
            (self.as_it_is if as_it_is else self.matrix)(ours, *files)
            self[f"{name}.{ours}"] = self.pop(f"{ours}.weight")

    def as_it_is(self, name, *files):
        """The same in the form that the file has: Q4_0 or 8 bits."""
        self[f"{name}.weight"] = stacked(self.file, *files)

    def norms(self, name, *files, eps, order=slice(None)):
        """The weights of the queries' and of the keys' norm, and epsilon, in one row. `order`: of each one's numbers."""
        both = [self.file.floats(n)[order] for n in files]
        self[name] = np.append(np.concatenate(both), eps).astype(np.float32)
