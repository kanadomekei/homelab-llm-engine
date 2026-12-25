"""A model that comes from MAX's own library, with our parts from modules.py in it, and whose weights come from a GGUF file.

What a new model has to add to `Borrowed`: its sizes, its name for every weight, and which parts of MAX's model ours replace.
"""

import mmap
import os

import numpy as np
from max import functional as F
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, TensorType
from max.nn import Module

from models.shared.gguf import GGUF, pack
from models.shared.layers import BF, F32, GPU, KERNELS, U8
from models.shared.modules import Conversation, expert_shapes

CHUNK = 2048  # the most tokens read at once
BUILT_FOR = 32768  # MAX's models want a length to be built; ours can be longer
FP8 = DType.float8_e4m3fn
KV_FP8 = os.environ.get("KV_FP8") == "1"  # store attention KV caches in FP8 (e4m3fn), halving KV VRAM


def kv_shape(c, l, max_len, spare=None):
    """Memory l's keys and values. A layer that sees only a window needs no more than that and `spare` positions, used in a circle."""
    if spare is not None and c.near[l]:
        max_len = min(max_len, c.window + spare)
    return [2, max_len, c.kv_heads[l], c.head_dim[l]]


def memory_of(c, l, max_len, spare=None):
    """What memory l keeps of the conversation, as (type, shape). Layer l has memory l; there can be more after the layers'."""
    if c.fixed[l]:
        return F32, [c.fixed_size[l]]
    return FP8 if KV_FP8 and l < c.layers else BF, kv_shape(c, l, max_len, spare)


class Whole(Module):
    """MAX's model with every memory it needs as an input. Returns the logits and the likeliest token(s)."""

    def __init__(self, model, places, run, without=0, memories=None, speculative=False):
        """`run(model, rows, conversation, offsets[, return_n_logits])` calls MAX's model and gives logits. The first `without` layers have
        no experts. `memories`: how many there are, if not one for each layer."""
        super().__init__()
        self.memories = memories
        self.without = without
        self.speculative = speculative
        self.model, self.run = model, run
        self.places = lambda: places  # hidden from Module, which looks for weights in its attributes

    def forward(self, rows, offsets, start, *rest):
        if self.speculative:
            return_n_logits, rest = rest[0], rest[1:]
        n = self.memories or len(self.model.layers)
        conversation, (state, one, *experts) = Conversation(rest[:n], start), rest[n:]
        for l in range(len(self.model.layers)):
            at = 4 * (l - self.without)
            self.places()[l] = state, *experts[max(at, 0) : max(at + 4, 0)], one
        if self.speculative:
            logits = self.run(self.model, rows, conversation, offsets, return_n_logits)
            return logits, F.argmax(logits, axis=-1).reshape([-1])
        logits = self.run(self.model, rows, conversation, offsets)
        return logits, F.argmax(logits, axis=-1).reshape([1])


class Borrowed:
    """A model's class gives `Config` (the sizes, from the file), `working`, `build`, `weights` and `expert_files`."""

    Config = None
    working = None  # bytes of VRAM for each token that is read at once, as measured
    words_scale = 1  # what the word table's rows are multiplied by
    speculative = False  # whether the graph takes return_n_logits and returns multi-token argmax
    pack = staticmethod(pack)  # the experts' weights from the file's layout to the kernels'

    # What stays open in a prepared graph has a name here instead of a number.
    slots = "slots"  # experts of each layer in VRAM
    length = "positions"  # of the memories that grow with the conversation
    state = (
        "state"  # numbers the expert cache keeps for each layer: only the kernels and the engine need to know
    )
    max_len, spare = BUILT_FOR, CHUNK

    def open(self, path, layers=None):
        """Opens the GPU and reads the sizes. `layers`: only the first ones of the model."""
        self.dev = Accelerator()
        self.session = InferenceSession(devices=[self.dev])
        self.file = GGUF(path)
        self.c = self.Config(self.file)
        self.c.layers = layers or self.c.layers
        c, n = self.c, self.c.layers
        c.without = getattr(c, "without", 0)  # how many layers at the beginning have no experts
        c.beside = getattr(
            c, "beside", 0
        )  # numbers that come with every token, after its row of the word table
        # The memories, first one for each layer. Is it one of `fixed_size` numbers that does not grow?
        c.fixed = list(getattr(c, "fixed", [False] * n)[:n])
        c.fixed_size = [getattr(c, "fixed_size", 0)] * n
        c.near, c.kv_heads, c.head_dim = list(c.near[:n]), list(c.kv_heads[:n]), list(c.head_dim[:n])
        if hasattr(c, "add_memories"):
            c.add_memories()

    def build(self):
        """MAX's model with our parts put in, as a `Whole`."""
        raise NotImplementedError

    def weights(self):
        """All weights except the experts and the word table, under MAX's names."""
        raise NotImplementedError

    def expert_files(self, l):
        """The file's names of layer l's two expert matrices; the tensors of one matrix go one above the other. None in a layer without."""
        raise NotImplementedError

    def pairs(self, tensor):
        """How the engine finds the numbers that come with every token (`beside`), if there are any. `tensor` says where one is."""
        return None

    def compile(self, weights):
        """Builds the model with all its weights in it, except the experts and the word table. Empties `weights`.

        MAX copies them to VRAM, but never lets go of what it was given. So all lie in one piece of memory of ours, whose pages go
        back to the system once the copies are made: that leaves 2 GB more of RAM for the experts of a large model.
        """
        whole = self.build()
        wanted = {name for name, _ in whole.parameters}
        assert wanted == weights.keys(), sorted(wanted ^ weights.keys())[:20]
        pages = lambda a: -(-a.nbytes // mmap.PAGESIZE) * mmap.PAGESIZE
        own = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        room, at, given = mmap.mmap(-1, sum(map(pages, weights.values())), own), 0, {}
        for name in list(weights):
            a = weights.pop(name)
            there = np.frombuffer(room, a.dtype, a.size, at).reshape(a.shape)
            there[...] = a
            given[name], at = Buffer.from_numpy(there), at + pages(a)
        compiled = whole.compile(
            *self.types(), weights=given, session=self.session, custom_extensions=KERNELS
        )
        self.dev.synchronize()
        room.madvise(mmap.MADV_DONTNEED)
        self.model = compiled.engine_model

    def types(self):
        """The graph's inputs, in the order `Whole` takes them."""
        c = self.c

        def memory(l):
            dtype, shape = memory_of(c, l, self.max_len, self.spare)
            return BufferType(dtype, shape if c.near[l] else [2, self.length, *shape[2:]], GPU)

        experts = [
            *(BufferType(U8, [self.slots, *s], GPU) for s in expert_shapes(c)),
            *(TensorType(U8, [c.experts, *s], DeviceRef.CPU()) for s in expert_shapes(c)),
        ]
        return [
            TensorType(F32, ["tokens", c.dim + c.beside], GPU),
            TensorType(DType.uint32, [2], GPU),
            TensorType(DType.int64, [1], GPU),
            *([TensorType(DType.int64, [1], DeviceRef.CPU())] if self.speculative else []),
            *map(memory, range(len(c.fixed))),
            BufferType(DType.int32, [c.layers, self.state], GPU),
            TensorType(F32, [1, 1], GPU),
            *experts * (c.layers - c.without),
        ]
