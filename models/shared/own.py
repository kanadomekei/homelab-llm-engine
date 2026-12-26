"""What the models have in common that MAX's own library does not have, so that they are put together here from its parts."""

from max import functional as F
from max.graph import BufferValue, TensorValue, ops
from max.nn import Module
from max.nn.sequential import ModuleList
from max.pipelines.architectures.gpt_oss_modulev3.gpt_oss import gather_variable_rows
from max.pipelines.architectures.qwen3_5_modulev3.layers.norm import RMSNorm
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import DeviceMesh

from models.shared.borrowed import Borrowed, Whole
from models.shared.layers import BF, F32, attend, turn, with_gate
from models.shared.modules import Linear8


def norm(c):
    return RMSNorm(c.dim, eps=c.eps, dtype=F32, weight_offset=0.0)


@F.functional
def attention(mixed: TensorValue, norms: TensorValue, kv: BufferValue, start: TensorValue, l, c, gated):
    """`mixed`: queries, keys, values, and if `gated` the gate of every number that comes out."""
    out = c.heads * c.head_dim[l]
    at = out + 2 * c.kv_heads[l] * c.head_dim[l]
    q = turn(mixed[:, :at] if gated else mixed, kv, start, c.heads, c.freq, norms=norms, norm_values=False)
    y = ops.reshape(attend(q, kv, start), [mixed.shape[0], out])
    return with_gate(mixed, y, at) if gated else y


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


class Stack(Module):
    """The layers one after the other, then what comes last, and the head. `mesh` is the GPU, as MAX's parts want it."""

    def __init__(self, c, layers, last, mesh):
        super().__init__()
        self.mesh = mesh
        self.layers = ModuleList(layers)
        self.last = last
        self.head = Linear8(c.vocab, c.dim, F32)

    def first(self, x, conversation):
        """What the first layer gets for the words' rows."""
        return x

    def forward(self, x, conversation, offsets, return_n_logits):
        x = self.first(x, conversation)
        for layer in self.layers:
            x = layer(x, conversation)
        rows, _ = gather_variable_rows(x, offsets, return_n_logits, self.mesh)
        return self.head(self.last(rows))


class Own(Borrowed):
    """A model's class gives `stack` in place of `build`."""

    def stack(self, places, mesh):
        raise NotImplementedError

    def build(self):
        mesh, places = DeviceMesh((self.dev,), (1,), ("tp",)), {}
        with F.lazy(), default_dtype(F32), default_device(mesh):
            return Whole(self.stack(places, mesh), places, lambda model, *given: model(*given), self.c)
