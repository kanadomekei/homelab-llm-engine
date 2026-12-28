"""What all models have in common: their sizes, the way through their layers, and how they become a graph with the weights of a GGUF file.

A family adds to `Definition`: a `Config` with its sizes, its layers (`stack`), and its name for every weight (`weights`).
"""

import mmap

import numpy as np
from max import functional as F
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, TensorType, ops
from max.nn import Module
from max.nn.sequential import ModuleList
from max.tensor import default_device, default_dtype
from max.tensor.sharding import DeviceMesh

from models.agreed import FAMILIES, FORMS
from models.gguf.file import GGUF
from models.parts.layers import F32, GPU, KERNELS, U8
from models.parts.modules import Linear8, expert_shapes

CHUNK = 2048  # the most tokens read at once, and so many positions more than its window has a circle


class Sizes:
    """A model's sizes, from the file. A family's `Config` adds its own, and `memories` (memories.py): first one for each layer."""

    kind = None  # general.architecture, which all names in the file begin with
    window = 0  # so many tokens the layers with a window see
    without = 0  # so many layers at the beginning have no experts
    beside = 0  # numbers that come with every token, after its row of the word table
    forms = {}  # that of the experts' weights in each layer that has some, as the kernels read it (`Definition.forms`)
    fp8_kv = False  # conversations are kept in 8 bits (e4m3fn), which takes half the VRAM

    def __init__(self, f, layers=None):
        """`layers`: only the first ones of the model."""
        assert f.meta["general.architecture"] == self.kind
        m = self.m = lambda k: f.meta[f"{self.kind}.{k}"]
        self.layers = layers or m("block_count")
        self.dim = m("embedding_length")
        self.vocab = len(f.meta["tokenizer.ggml.tokens"])
        self.eps = m("attention.layer_norm_rms_epsilon")
        self.heads = m("attention.head_count")
        self.experts = f.meta.get(f"{self.kind}.expert_count", 0)
        if self.experts:
            self.k = m("expert_used_count")  # by each token
            self.ffn = m("expert_feed_forward_length")
        else:
            self.without = self.layers
            if not FAMILIES[self.kind].get("without_experts"):
                raise SystemExit(
                    f"this model has no experts: for {self.kind} there is no definition without them yet"
                )


class Conversation:
    """What the layers get besides the tokens: every part's memory, where the new tokens start, and the experts' places."""

    def __init__(self, layers, start, state, one, experts):
        self.layers, self.start = layers, start
        self.state, self.one, self.experts = state, one, experts


class Stack(Module):
    """The layers one after the other, then what comes last, and the head."""

    def __init__(self, c, layers, last, head=Linear8):
        super().__init__()
        self.layers = ModuleList(layers)
        self.last = last
        self.head = head(c.vocab, c.dim, F32)

    def first(self, x, conversation):
        """What the first layer gets for the words' rows."""
        return x

    def forward(self, x, conversation, wanted):
        """`wanted` takes the rows whose logits are wanted."""
        x = self.first(x, conversation)
        for layer in self.layers:
            x = layer(x, conversation)
        return self.head(self.last(wanted(x)))


def last_rows(x, offsets, n):
    """The last `n` rows of x, which ends at the second of the `offsets`."""
    back = ops.range(n[0], 0, -1, out_dim="wanted", device=GPU, dtype=DType.int64)
    return ops.gather(x, offsets[1].cast(DType.int64) - back, axis=0)


class Whole(Module):
    """A model with every memory it needs as an input. Returns the logits and the likeliest token(s)."""

    def __init__(self, model, c, names):
        """`names`: of what `forward` gets, in that order (`Definition.inputs`)."""
        super().__init__()
        self.model, self.names = model, names
        self.memories, self.with_experts = len(c.memories), range(c.without, c.layers)

    def forward(self, *inputs):
        given = dict(zip(self.names, inputs, strict=True))
        memories = [given[f"memory.{i}"] for i in range(self.memories)]
        places = {l: [given[name] for name in expert_inputs(l)] for l in self.with_experts}
        conversation = Conversation(memories, given["start"], given.get("cache"), given.get("one"), places)

        def wanted(x):
            return F.functional(last_rows)(x, given["ends"], given["wanted"])

        logits = self.model(given["rows"], conversation, wanted)
        return logits, F.argmax(logits, axis=-1).reshape([-1])


def expert_inputs(l):
    """The names of the graph's inputs for the experts of layer `l`: both matrices' slots in VRAM, then all experts in RAM."""
    return [f"{where}.{l}.{matrix}" for where in ("slots", "experts") for matrix in "ab"]


class Definition:
    """One model, put together from a GGUF file. A family's class says how."""

    Config = Sizes
    fp8_kv = False
    words_scale = 1  # what the word table's rows are multiplied by

    # What stays open in a prepared graph has a name here instead of a number.
    slots = "slots"  # experts of each layer in VRAM
    length = "positions"  # of the memories that grow with the conversation
    state = (
        "state"  # numbers the expert cache keeps for each layer: only the kernels and the engine need to know
    )

    # What a family gives

    def stack(self):
        """The layers, as a `Stack`."""
        raise NotImplementedError

    def weights(self):
        """All weights except the experts and the word table, by the names that `stack` gives them."""
        raise NotImplementedError

    def expert_files(self, l):
        """The file's names of layer l's two expert matrices; the tensors of one matrix go one above the other. None in a layer without."""
        if l < self.c.without:
            return [], []
        name = "blk.{}.ffn_{}_exps.weight".format
        return [name(l, "gate"), name(l, "up")], [name(l, "down")]

    def pairs(self, tensor):
        """How the engine finds the numbers that come with every token (`beside`), if there are any. `tensor` says where one is."""
        return None

    # The same for all

    def open(self, path, layers=None):
        """Opens the GPU and reads the sizes."""
        self.dev = Accelerator()
        self.session = InferenceSession(devices=[self.dev])
        self.file = GGUF(path)
        self.c = self.Config(self.file, layers)
        self.c.fp8_kv = self.fp8_kv
        self.c.forms = self.forms()

    def forms(self):
        """The form in which the kernels read the experts of each layer. It follows from the file's, if the family's layers can work with
        that: some forms come with numbers beside the weights, for which the layers must have a place."""
        usable = FAMILIES[self.c.kind]["experts"]
        out = {}
        for l in range(self.c.without, self.c.layers):
            kinds = {self.file.kind(n) for names in self.expert_files(l) for n in names}
            read = {FORMS[kind].get("experts") for kind in kinds}
            if len(read) != 1 or not read <= set(usable):
                raise SystemExit(
                    f"the experts of layer {l} are in {' and '.join(sorted(kinds))}. {self.c.kind} can have them in one of: "
                    + ", ".join(k for k, form in FORMS.items() if form.get("experts") in usable)
                )
            out[l] = read.pop()
        return out

    def build(self):
        mesh = DeviceMesh((self.dev,), (1,), ("tp",))  # the GPU, as MAX's parts want it
        with F.lazy(), default_dtype(F32), default_device(mesh):
            return Whole(self.stack(), self.c, [*self.inputs()])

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
            *self.inputs().values(), weights=given, session=self.session, custom_extensions=KERNELS
        )
        self.dev.synchronize()
        room.madvise(mmap.MADV_DONTNEED)
        self.model = compiled.engine_model

    def inputs(self):
        """What a step of the graph is given, {name: type}. The engine finds the names in model.json (engine/runtime/engine.mojo)."""
        c, cpu = self.c, DeviceRef.CPU()
        out = {
            "rows": TensorType(F32, ["tokens", c.dim + c.beside], GPU),
            "ends": TensorType(DType.uint32, [2], GPU),
            "start": TensorType(DType.int64, [1], GPU),
            "wanted": TensorType(
                DType.int64, [1], cpu
            ),  # for how many of the last tokens the logits are wanted
        }
        for i, m in enumerate(c.memories):
            out[f"memory.{i}"] = BufferType(*m.described(c, self.length, CHUNK), GPU)
        if c.without < c.layers:
            out["cache"] = BufferType(DType.int32, [c.layers, self.state], GPU)
            out["one"] = TensorType(F32, [1, 1], GPU)
        for l in range(c.without, c.layers):
            shapes = expert_shapes(c, l)
            types = [BufferType(U8, [self.slots, *s], GPU) for s in shapes]
            types += [TensorType(U8, [c.experts, *s], cpu) for s in shapes]
            out |= zip(expert_inputs(l), types)
        return out
