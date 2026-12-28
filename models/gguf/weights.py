"""A model's weights from its file, by the names and in the forms that our parts want."""

import numpy as np

from models.gguf.forms import UNPACK, pack, rounded_8, split_8


def stacked(f, *names):
    """Matrices one above the other, as what a Linear4 (Q4_0) or a Linear8 (Q8_0) needs."""
    kinds = {f.kind(n) for n in names}
    if len(kinds) > 1 or not kinds <= {"q4_0", "q8_0"}:
        raise SystemExit(
            f"{' and '.join(names)} should all be in q4_0 or all in q8_0, not in {', '.join(sorted(kinds))}"
        )
    raw = np.concatenate([np.array(f.raw(n)[0]) for n in names])
    if f.kind(names[0]) == "q4_0":
        return {"weight": pack(raw)}
    weight, scale = split_8(raw)
    return {"weight": weight, "scale": scale}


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
