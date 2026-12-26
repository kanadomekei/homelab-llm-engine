"""Our parts in the form of MAX modules, to put into a model from MAX's own library in place of its parts.

What stays from the library is how a model is put together: its layers, norms and routers. `out` is the type of the values a part hands on.
"""

from max import functional as F
from max.dtype import DType
from max.graph import BufferValue, TensorValue
from max.nn import Module
from max.tensor import Tensor

from models.shared.layers import (
    BF,
    F16,
    F32,
    I8,
    MXFP4,
    Q4_0,
    U8,
    dense_4,
    linear_4,
    linear_8,
    moe_while_copying,
)


def packed(rows, columns):
    """The shape of a 4-bit matrix with its scales, in bytes."""
    return [rows, columns * 9 // 16]


def expert_shapes(c):
    """An expert's two matrices: gate above up, and down."""
    return packed(2 * c.ffn, c.dim), packed(c.dim, c.ffn)


# Our operations, as modules call them


@F.functional
def product(x: TensorValue, matrix: TensorValue, out):
    return linear_4(x.cast(BF), matrix).cast(out)


@F.functional
def product_8(x: TensorValue, matrix: TensorValue, scale: TensorValue, out):
    return linear_8(x.cast(BF), matrix, scale).cast(out)


@F.functional
def dense(x: TensorValue, gate_up: TensorValue, down: TensorValue, act, out):
    return dense_4(x.cast(BF), gate_up, down, act).cast(out)


@F.functional
def cached_experts(
    x: TensorValue,
    weight: TensorValue,
    index: TensorValue,
    state: BufferValue,
    pool_a: BufferValue,
    pool_b: BufferValue,
    host_a: TensorValue,
    host_b: TensorValue,
    extra_a: TensorValue,
    extra_b: TensorValue,
    l,
    c,
    out,
    act,
    form,
):
    pools, hosts, index = [pool_a, pool_b], [host_a, host_b], index.cast(DType.int32)
    extra = [extra_a, extra_b]
    y = moe_while_copying(
        x.cast(BF), weight.cast(F32), index, l, state, pools, hosts, extra, c, act=act, form=form
    )
    return y.cast(out)


# The parts


class Rows(Module):
    """For a word table: the CPU has looked the words up already (`Engine.look_up` in engine/runtime/engine.mojo)."""

    def forward(self, x):
        return x


class Linear4(Module):
    """For a Linear: the weight stays in 4 bits."""

    def __init__(self, rows, columns, out):
        super().__init__()
        self.weight = Tensor.zeros(packed(rows, columns), dtype=U8)
        self.out = out

    def forward(self, x):
        return product(x, self.weight, self.out)


class Linear8(Module):
    """For a Linear with 8-bit weights and one scale for every 32 of them, and perhaps a bias."""

    def __init__(self, rows, columns, out, bias=False):
        super().__init__()
        self.weight = Tensor.zeros([rows, columns], dtype=I8)
        self.scale = Tensor.zeros([rows, columns // 32], dtype=F16)
        self.bias = Tensor.zeros([rows], dtype=F32) if bias else None
        self.out = out

    def forward(self, x):
        y = product_8(x, self.weight, self.scale, self.out)
        return y if self.bias is None else y + self.bias


class Dense4(Module):
    """For an MLP with a gate. `act` is its activation, as for the experts."""

    def __init__(self, dim, width, out, act):
        super().__init__()
        self.gate_up = Tensor.zeros(packed(2 * width, dim), dtype=U8)
        self.down = Tensor.zeros(packed(dim, width), dtype=U8)
        self.out, self.act = out, act

    def forward(self, x):
        return dense(x, self.gate_up, self.down, self.act, self.out)


class CachedExperts(Module):
    """For a mixture of experts: its router and norm (if it has one), our cache."""

    def __init__(self, old, l, c, places, out, act, form=Q4_0):
        """`places[l]` is layer l's part of the cache; the model fills it in before its layers run.

        `act` is the experts' activation. `form`: that of their weights. With MXFP4, both matrices have biases.
        """
        super().__init__()
        self.gate = old.gate
        if hasattr(old, "pre_expert_norm"):
            self.pre_expert_norm = old.pre_expert_norm
        self.place = lambda: places[l]
        self.l, self.c, self.out, self.act, self.form = l, c, out, act, form
        if form == MXFP4:
            self.gate_up_bias = Tensor.zeros([c.experts, 2 * c.ffn], dtype=F32)
            self.down_bias = Tensor.zeros([c.experts, c.dim], dtype=F32)

    def forward(self, x):
        index, weight = self.gate(x)
        *place, one = self.place()
        extra = (self.gate_up_bias, self.down_bias) if self.form == MXFP4 else (one, one)
        if hasattr(self, "pre_expert_norm"):
            x = self.pre_expert_norm(x)
        return cached_experts(x, weight, index, *place, *extra, self.l, self.c, self.out, self.act, self.form)


class Conversation:
    """What the attention gets as its memory: every layer's keys and values, and where the new tokens start."""

    def __init__(self, layers, start):
        self.layers, self.start = layers, start
