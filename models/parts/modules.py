"""Our operations in the form of MAX modules: the parts that several families of models are put together from.

Values go from part to part in float32: bfloat16 is a little too coarse on long texts (docs/log/max-model.md). `out` is the type of what a
product gives: BF for what is wide, or goes into an operation of ours, which works with that.
"""

from max import functional as F
from max.dtype import DType
from max.graph import BufferValue, TensorValue, ops
from max.nn import Module
from max.nn.norm import RMSNorm
from max.tensor import Tensor

from models.agreed import AGREED
from models.parts.layers import (
    BF,
    F16,
    F32,
    I8,
    U8,
    attend,
    dense_4,
    linear_4,
    linear_8,
    moe_while_copying,
    turn,
    with_gate,
)

WEIGHTS = AGREED["weights"]  # the forms of experts, by the numbers that the kernels have for them


def packed(rows, columns, bits=4):
    """The shape of a 4-bit or 8-bit matrix with its scales, in bytes."""
    return [rows, columns * (2 * bits + 1) // 16]


def expert_shapes(c, l):
    """The two matrices of an expert of layer l: gate above up, and down."""
    bits = 8 if c.forms[l] == "q8_0" else 4
    return packed(2 * c.ffn, c.dim, bits), packed(c.dim, c.ffn, bits)


# Our operations, as modules call them


@F.functional
def product(x: TensorValue, matrix: TensorValue, out):
    return linear_4(x.cast(BF), matrix).cast(out)


@F.functional
def product_8(x: TensorValue, matrix: TensorValue, scale: TensorValue, out):
    return linear_8(x.cast(BF), matrix, scale).cast(out)


@F.functional
def dense(x: TensorValue, gate_up: TensorValue, down: TensorValue, act):
    return dense_4(x.cast(BF), gate_up, down, act).cast(F32)


@F.functional
def attention(mixed: TensorValue, norms: TensorValue, kv: BufferValue, start: TensorValue, l, c, gated):
    """`mixed`: queries, keys, values, and if `gated` the gate of every number that comes out."""
    out = c.heads * c.head_dim[l]
    at = out + 2 * c.kv_heads[l] * c.head_dim[l]
    q = turn(mixed[:, :at] if gated else mixed, kv, start, c.heads, c.freq, norms=norms, norm_values=False)
    y = ops.reshape(attend(q, kv, start), [mixed.shape[0], out])
    return with_gate(mixed, y, at) if gated else y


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
    act,
    form,
    out,
):
    pools, hosts, index = [pool_a, pool_b], [host_a, host_b], index.cast(DType.int32)
    extra = [extra_a, extra_b]
    y = moe_while_copying(
        x.cast(BF), weight, index, l, state, pools, hosts, extra, c, act=act, form=WEIGHTS.index(form)
    )
    return y.cast(out)


# The parts


def norm(c):
    return RMSNorm(c.dim, c.eps)


class Linear4(Module):
    """A product with a matrix that stays in 4 bits."""

    def __init__(self, rows, columns, out):
        super().__init__()
        self.weight = Tensor.zeros(packed(rows, columns), dtype=U8)
        self.out = out

    def forward(self, x):
        return product(x, self.weight, self.out)


class Linear8(Module):
    """The same with 8-bit weights and one scale for every 32 of them, and perhaps a bias."""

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
    """An MLP with a gate, in 4 bits. `act` is its activation, as for the experts."""

    def __init__(self, dim, width, act):
        super().__init__()
        self.gate_up = Tensor.zeros(packed(2 * width, dim), dtype=U8)
        self.down = Tensor.zeros(packed(dim, width), dtype=U8)
        self.act = act

    def forward(self, x):
        return dense(x, self.gate_up, self.down, self.act)


class Attention(Module):
    """Looks at all tokens before, with norms for queries and keys. `matrix`: Linear4 or Linear8."""

    def __init__(self, l, c, gated=False, matrix=Linear8):
        super().__init__()
        self.l, self.c, self.gated = l, c, gated
        out = c.heads * c.head_dim[l]
        self.mixed = matrix((2 if gated else 1) * out + 2 * c.kv_heads[l] * c.head_dim[l], c.dim, BF)
        self.norms = Tensor.zeros([2 * c.head_dim[l] + 1], dtype=F32)
        self.out = matrix(c.dim, out, F32)

    def forward(self, x, conversation):
        kv = conversation.layers[self.l]
        return self.out(
            attention(self.mixed(x), self.norms, kv, conversation.start, self.l, self.c, self.gated)
        )


class CachedExperts(Module):
    """The experts from the cache. `router` says for every token which of them it uses, and how much of each."""

    def __init__(self, router, l, c, act, out=F32):
        """`act` is the experts' activation. The form of their weights is that of the file (`c.forms`). With MXFP4, both matrices have
        biases. With NVFP4, each expert has a number for each matrix that multiplies its products.
        """
        super().__init__()
        self.router = router
        self.l, self.c, self.act, self.form, self.out = l, c, act, c.forms[l], out
        if self.form == "mxfp4":
            self.gate_up_bias = Tensor.zeros([c.experts, 2 * c.ffn], dtype=F32)
            self.down_bias = Tensor.zeros([c.experts, c.dim], dtype=F32)
        if self.form == "nvfp4":
            self.gate_up_scale = Tensor.zeros([c.experts, 1], dtype=F32)
            self.down_scale = Tensor.zeros([c.experts, 1], dtype=F32)

    def forward(self, x, conversation, asks=None):
        """`asks`: what the router looks at, if not `x`."""
        index, weight = self.router(x if asks is None else asks)
        at, one = conversation, conversation.one
        bias = one, one
        if self.form == "mxfp4":
            bias = self.gate_up_bias, self.down_bias
        if self.form == "nvfp4":
            bias = self.gate_up_scale, self.down_scale
        places = at.state, *at.experts[self.l]
        return cached_experts(x, weight, index, *places, *bias, self.l, self.c, self.act, self.form, self.out)
