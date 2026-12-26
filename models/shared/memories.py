"""What the parts of a model remember of a conversation. The engine keeps it, and knows the same three kinds (engine/memory/layers.mojo)."""

from dataclasses import dataclass

from max.dtype import DType

from models.shared.agreed import AGREED

# keys and values for every position; for the last ones only, in a circle; so many numbers, which every token changes
ALL, WINDOW, FIXED = AGREED["memories"]
TYPES = {DType.bfloat16: "bf16", DType.float8_e4m3fn: "fp8", DType.float32: "f32"}


@dataclass(frozen=True)
class Memory:
    kind: str
    heads: int = 0  # of keys, and of values
    head_dim: int = 0
    size: int = 0  # with FIXED
    exact: bool = False  # never in 8 bits

    def described(self, c, length, spare):
        """(type, shape). `length`: positions of a conversation. A layer that sees only a window has room for that and `spare` more."""
        if self.kind == FIXED:
            return DType.float32, [self.size]
        dtype = DType.float8_e4m3fn if c.fp8_kv and not self.exact else DType.bfloat16
        positions = c.window + spare if self.kind == WINDOW else length
        return dtype, [2, positions, self.heads, self.head_dim]

    def about(self, c, spare):
        """The same for the engine, with 0 positions where they grow with the conversation."""
        dtype, shape = self.described(c, 0, spare)
        return {"kind": self.kind, "type": TYPES[dtype], "shape": shape}
