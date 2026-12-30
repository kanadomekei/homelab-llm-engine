"""Small steps around the products: the activations of gated MLPs, and rounding a product's input to 8 bits."""

from std.math import exp, round
from std.memory import bitcast

comptime Eight = SIMD[DType.float32, 8]


trait Activation:
    """What the first half of a gated MLP goes through before it multiplies the second."""

    @staticmethod
    def joined(gate: Eight, up: Eight) -> Eight:
        ...


comptime ActivationOf[name: StaticString]: Activation = Gelu if name == "gelu" else Clamped if name == "clamped" else Situ if name == "situ" else Silu
"""By the names that models/families/ uses. An operation asks `known_activation` first."""


def known_activation(name: StringSpan) -> Bool:
    return name == "silu" or name == "gelu" or name == "clamped" or name == "situ"


struct Silu(Activation):
    @staticmethod
    @always_inline
    def joined(gate: Eight, up: Eight) -> Eight:
        return gate / (1 + exp(-gate)) * up


struct Gelu(Activation):
    """In the tanh form, with tanh(a) = 1 - 2 / (exp(2a) + 1)."""

    @staticmethod
    @always_inline
    def joined(gate: Eight, up: Eight) -> Eight:
        return gate * (1 - 1 / (exp(1.5957691216057308 * (gate + 0.044715 * gate * gate * gate)) + 1)) * up


struct Clamped(Activation):
    """gpt-oss' sharper silu, both halves held within 7, and 1 added to the second."""

    @staticmethod
    @always_inline
    def joined(gate: Eight, up: Eight) -> Eight:
        var a = min(gate, 7)
        return a / (1 + exp(-1.702 * a)) * (min(max(up, -7), 7) + 1)


struct Situ(Activation):
    """Inkling's. Both halves are held within a size by tanh, 4 and 25, and the first is multiplied by its sigmoid."""

    @staticmethod
    @always_inline
    def joined(gate: Eight, up: Eight) -> Eight:
        return _held(gate, 4) / (1 + exp(-gate)) * _held(up, 25)


@always_inline
def _held(x: Eight, most: Float32) -> Eight:
    """most * tanh(x / most)."""
    return most - 2 * most / (exp(x * (2 / most)) + 1)


@always_inline
def _rounded(k: Int) -> Int:
    """Bytes of `k` values rounded to 8 bits: every 32 have a float32 scale and an Int32, 8 times their sum."""
    return k + k // 32 * 8


@always_inline
def _write_rounded(row: MutPointer[UInt8, MutUntrackedOrigin], k: Int, part: Int, x: SIMD[DType.float32, 32]):
    """Rounds 32 numbers, group `part` of a row of `k`, to 8-bit whole numbers and writes them with their scale and sum."""
    var most = Float32(0)
    comptime for l in range(32):
        most = max(most, abs(x[l]))
    var scale = most / 127
    var by = 1 / scale if most > 0 else Float32(0)
    var whole = SIMD[DType.uint32, 8](0)
    var sum = Int32(0)
    comptime for l in range(32):
        var v = Int32(round(x[l] * by))
        sum += v
        whole[l // 4] |= (bitcast[DType.uint32](v) & 255) << UInt32(8 * (l % 4))
    comptime for j in range(2):
        row.unsafe_offset(part * 32 + 16 * j).unsafe_bitcast[UInt32]().unsafe_store[width=4, alignment=16](0, whole.slice[4, offset=4 * j]())
    row.unsafe_offset(k + part * 8).unsafe_bitcast[UInt32]().unsafe_store[width=2, alignment=8](0, SIMD[DType.uint32, 2](bitcast[DType.uint32](scale), bitcast[DType.uint32](8 * sum)))
