"""The parts of layers that several families of models share, as MAX modules.

Values go from part to part in float32: bfloat16 is a little too coarse on long texts (docs/log/max-model.md). `out` is the type of what a
product gives: BF for what is wide, or goes into an operation of ours, which works with that.
"""

from max import functional as F
from max.nn import Module
from max.nn.norm import RMSNorm
from max.tensor import Tensor

from models.graph.operations import BF, F32, U8, attend, cached_experts, dense, product, turn, with_gate
from models.graph.sizes import packed


def norm(c):
    return RMSNorm(c.dim, c.eps)


class Linear(Module):
    """A product with a matrix in one of the forms of products/weights.mojo, and perhaps a bias."""

    def __init__(self, rows, columns, out, bias=False, form="q8_0"):
        super().__init__()
        self.weight = Tensor.zeros(packed(rows, columns, form), dtype=U8)
        self.bias = Tensor.zeros([rows], dtype=F32) if bias else None
        self.out, self.form = out, form

    def forward(self, x):
        y = product(x, self.weight, self.form, self.out)
        return y if self.bias is None else y + self.bias


class Dense(Module):
    """An MLP with a gate, in 4 bits. `act` is its activation, as for the experts."""

    def __init__(self, dim, width, act, form="q4_0"):
        super().__init__()
        self.gate_up = Tensor.zeros(packed(2 * width, dim, form), dtype=U8)
        self.down = Tensor.zeros(packed(dim, width, form), dtype=U8)
        self.act, self.form = act, form

    def forward(self, x):
        return dense(x, self.gate_up, self.down, self.act, self.form)


class Attention(Module):
    """Looks at all tokens before, with norms for queries and keys. With `gated`, every number that comes out has a gate."""

    def __init__(self, l, c, gated=False, form="q8_0"):
        super().__init__()
        self.l, self.c, self.gated = l, c, gated
        out = c.heads * c.head_dim[l]
        self.gates_at = out + 2 * c.kv_heads[l] * c.head_dim[l]  # after queries, keys and values
        self.mixed = Linear(self.gates_at + (out if gated else 0), c.dim, BF, form=form)
        self.norms = Tensor.zeros([2 * c.head_dim[l] + 1], dtype=F32)
        self.out = Linear(c.dim, out, F32, form=form)

    def seen(self, x, conversation):
        """Which positions each token looks at, for `attend`. None: all before it."""
        return None

    def forward(self, x, conversation):
        c, kv, start = self.c, conversation.layers[self.l], conversation.start
        mixed = self.mixed(x)
        qkv = mixed[:, : self.gates_at] if self.gated else mixed
        q = turn(qkv, kv, start, c.heads, c.freq, norms=self.norms, norm_values=False)
        y = attend(q, kv, start, seen=self.seen(x, conversation))
        return self.out(with_gate(mixed, y, self.gates_at) if self.gated else y)


class TopRouter(Module):
    """The experts with the `k` highest scores, chosen with a bias that does not count in their shares, which add up to 1."""

    def __init__(self, c):
        super().__init__()
        self.k = c.k
        self.weight = Tensor.zeros([c.experts, c.dim], dtype=F32)
        self.bias = Tensor.zeros([c.experts], dtype=F32)

    def forward(self, x):
        chosen, index = F.top_k(F.sigmoid(x @ self.weight.transpose(0, 1)) + self.bias, self.k, axis=-1)
        share = chosen - F.gather(self.bias, index, axis=0)
        return index, share / (F.sum(share, axis=-1) + 1e-6)


class CachedExperts(Module):
    """The experts from the cache. `router` says for every token which of them it uses, and how much of each."""

    def __init__(self, router, l, c, act, out=F32):
        """`act` is the experts' activation. The form of their weights is that of the file (`c.forms`). With MXFP4, both matrices have
        biases. With NVFP4, each expert has a number for each matrix that multiplies its products.
        """
        super().__init__()
        self.router = router
        self.l, self.act, self.form, self.out = l, act, c.forms[l], out
        if self.form == "mxfp4":
            self.gate_up_bias = Tensor.zeros([c.experts, 2 * c.ffn], dtype=F32)
            self.down_bias = Tensor.zeros([c.experts, c.dim], dtype=F32)
        if self.form == "nvfp4":
            self.gate_up_scale = Tensor.zeros([c.experts, 1], dtype=F32)
            self.down_scale = Tensor.zeros([c.experts, 1], dtype=F32)

    def forward(self, x, conversation, asks=None):
        """`asks`: what the router looks at, if not `x`."""
        index, share = self.router(x if asks is None else asks)
        cache = conversation.cache
        beside = [cache.one] * 2
        if self.form == "mxfp4":
            beside = [self.gate_up_bias, self.down_bias]
        if self.form == "nvfp4":
            beside = [self.gate_up_scale, self.down_scale]
        how = {"act": self.act, "form": self.form, "out": self.out}
        places = cache.slots[self.l], cache.experts[self.l]
        return cached_experts(x, share, index, cache.state, self.l, *places, beside, **how)
