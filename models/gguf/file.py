"""Reads what a GGUF file says about its model, and where its tensors are."""

import re
import struct

import numpy as np

from models.agreed import FORMS
from models.gguf.forms import UNPACK, form_of

KINDS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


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
        kind = form_of(kind)
        row = shape[-1] // FORMS[kind]["weights"] * FORMS[kind]["bytes"]
        size = int(np.prod(shape[:-1], dtype=np.int64)) * row
        return part.data[at : at + size].reshape(*shape[:-1], row), kind

    def kind(self, name):
        """The name of its form."""
        return form_of(self.at[name][1])

    def floats(self, name):
        raw, kind = self.raw(name)
        raw = np.array(raw)
        if kind == "f32":
            return raw.view(np.float32)
        return UNPACK[kind](raw)
