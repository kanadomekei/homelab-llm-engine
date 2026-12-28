"""A whole model: the way through its layers, and what every step of it is given."""

from dataclasses import dataclass

from max import functional as F
from max.dtype import DType
from max.graph import BufferType, DeviceRef, TensorType, TensorValue, ops
from max.nn import Module
from max.nn.sequential import ModuleList
from max.tensor import Tensor

from models.graph.modules import Linear
from models.graph.operations import F32, GPU, U8
from models.graph.sizes import expert_shapes

CHUNK = 2048  # the most tokens read at once, and so many positions more than its window has a circle

# What stays open in a prepared graph has a name here instead of a number.
SLOTS = "slots"  # experts of each layer in VRAM
LENGTH = "positions"  # of the memories that grow with the conversation
STATE = "state"  # numbers the expert cache keeps for each layer: only the kernels and the engine need to know


@dataclass
class Cache:
    """Where the experts are. `slots` and `experts`, by layer: both matrices' places in VRAM, and all of them in RAM."""

    state: Tensor
    one: Tensor  # a 1, for the forms of weights that have nothing beside them
    slots: dict
    experts: dict


@dataclass
class Conversation:
    """What the layers get besides the tokens."""

    layers: list  # every part's memory
    start: Tensor  # the position of the first new token
    cache: Cache | None
    beside: Tensor | None = None  # numbers that come with every token, after its row of the word table


def _places(l):
    """The names of a layer's inputs: both matrices' slots in VRAM, then all experts in RAM."""
    return [[f"{where}.{l}.{matrix}" for matrix in "ab"] for where in ("slots", "experts")]


def step_inputs(c):
    """What a step of the graph is given, {name: type}. The engine finds the names in model.json (engine/runtime/engine.mojo)."""
    cpu = DeviceRef.CPU()
    out = {
        "rows": TensorType(F32, ["tokens", c.dim + c.beside], GPU),
        "ends": TensorType(DType.uint32, [2], GPU),
        "start": TensorType(DType.int64, [1], GPU),
        "wanted": TensorType(DType.int64, [1], cpu),  # for how many of the last tokens the logits are wanted
    }
    for i, m in enumerate(c.memories):
        out[f"memory.{i}"] = BufferType(*m.described(c, LENGTH, CHUNK), GPU)
    if c.with_experts:
        out["cache"] = BufferType(DType.int32, [c.layers, STATE], GPU)
        out["one"] = TensorType(F32, [1, 1], GPU)
    for l in c.with_experts:
        slots, experts = _places(l)
        for name, shape in zip(slots, expert_shapes(c, l)):
            out[name] = BufferType(U8, [SLOTS, *shape], GPU)
        for name, shape in zip(experts, expert_shapes(c, l)):
            out[name] = TensorType(U8, [c.experts, *shape], cpu)
    return out


@F.functional
def last_rows(x: TensorValue, offsets: TensorValue, n: TensorValue):
    """The last `n` rows of x, which ends at the second of the `offsets`."""
    back = ops.range(n[0], 0, -1, out_dim="wanted", device=GPU, dtype=DType.int64)
    return ops.gather(x, offsets[1].cast(DType.int64) - back, axis=0)


class Stack(Module):
    """The layers one after the other, then what comes last, and the head."""

    def __init__(self, c, layers, last, head_rows=None, form="q8_0"):
        super().__init__()
        self.layers = ModuleList(layers)
        self.last = last
        self.head = Linear(head_rows or c.vocab, c.dim, F32, form=form)

    def first(self, x, conversation):
        """What the first layer gets for the words' rows."""
        return x

    def forward(self, x, conversation, wanted):
        """`wanted` takes the rows whose logits are wanted."""
        x = self.first(x, conversation)
        for layer in self.layers:
            x = layer(x, conversation)
        return self.head(self.last(wanted(x)))


class Whole(Module):
    """A model with every memory it needs as an input (`step_inputs`). Returns the logits and the likeliest token(s)."""

    def __init__(self, model, c):
        super().__init__()
        self.model, self.names = model, [*step_inputs(c)]
        self.memories, self.with_experts = len(c.memories), c.with_experts

    def forward(self, *inputs):
        given = dict(zip(self.names, inputs, strict=True))
        cache = None
        if self.with_experts:
            of = {l: [[given[name] for name in names] for names in _places(l)] for l in self.with_experts}
            slots, experts = ({l: both[i] for l, both in of.items()} for i in range(2))
            cache = Cache(given["cache"], given["one"], slots, experts)
        memories = [given[f"memory.{i}"] for i in range(self.memories)]
        conversation = Conversation(memories, given["start"], cache)
        logits = self.model(
            given["rows"], conversation, lambda x: last_rows(x, given["ends"], given["wanted"])
        )
        return logits, F.argmax(logits, axis=-1).reshape([-1])
