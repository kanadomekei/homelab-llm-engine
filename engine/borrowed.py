"""An engine whose model comes from MAX's own library, with our parts from modules.py in it, and whose weights come from a GGUF file.

What a new model has to add to `Borrowed`: its sizes, its name for every weight, and which parts of MAX's model ours replace.
"""

import ctypes
import mmap
from concurrent.futures import ThreadPoolExecutor
from math import prod

import numpy as np
from max import functional as F
from max.driver import Buffer
from max.dtype import DType
from max.graph import BufferType, DeviceRef, TensorType
from max.nn import Module

from engine.cache import WIDTH, new_state, pinned
from engine.conversations import Conversations
from engine.engine import Engine, timed, to_host
from engine.gguf import GGUF, pack, split, unpack
from engine.layers import BF, DELTA_MEMORY, F32, GPU, KERNELS, U8
from engine.modules import Conversation, expert_shapes
from engine.room import fit, spare_ram


def kv_shape(c, l, max_len, spare=None):
    """Layer l's keys and values. A layer that sees only a window needs no more than that and `spare` positions, used in a circle."""
    if spare is not None and c.near[l]:
        max_len = min(max_len, c.window + spare)
    return [2, max_len, c.kv_heads[l], c.head_dim[l]]


def memory_of(c, l, max_len, spare=None):
    """What layer l remembers of the conversation, as (type, shape)."""
    if c.fixed[l]:
        return F32, [DELTA_MEMORY]
    return BF, kv_shape(c, l, max_len, spare)


class Whole(Module):
    """MAX's model with every memory it needs as an input. Returns the logits and the likeliest token."""

    def __init__(self, model, places, run):
        """`run(model, rows, conversation, offsets)` calls MAX's model and gives the last token's logits."""
        super().__init__()
        self.model, self.run = model, run
        self.places = lambda: places  # hidden from Module, which looks for weights in its attributes

    def forward(self, rows, offsets, start, *rest):
        n = len(self.model.layers)
        conversation, (state, one, *experts) = Conversation(rest[:n], start), rest[n:]
        for l in range(n):
            self.places()[l] = state, *experts[4 * l : 4 * l + 4], one
        logits = self.run(self.model, rows, conversation, offsets)
        return logits, F.argmax(logits, axis=-1).reshape([1])


class Borrowed(Engine):
    """A model's class gives `Config` (the sizes, from the file), `slots`, `build`, `weights` and `expert_files`."""

    Config = None
    slots = None  # experts of each layer in VRAM
    working = None  # bytes of VRAM for each token that is read at once, as benchmarks/working_memory.py shows
    words_scale = 1  # what the word table's rows are multiplied by
    pack = staticmethod(pack)  # the experts' weights from the file's layout to the kernels'

    def __init__(
        self,
        path,
        slots=None,
        max_len=2048,
        log=print,
        layers=None,
        chunk=2048,
        hosts=None,
        vram=None,
        keep=0,
    ):
        """`slots`: a number, or "fit" for as many as fit into the free VRAM, or into `vram` bytes of it.
        `keep`: the most bytes of RAM for conversations that had to make way for others; None for what the PC can spare, up to 2 GB.

        `hosts`: the experts another engine has put in RAM, to use them too instead of reading the file again.
        """
        self.file = GGUF(path)
        self.c = c = self.Config(self.file)
        c.layers = layers or c.layers
        c.fixed = getattr(c, "fixed", [False] * c.layers)  # which layers have linear attention
        self.spare = chunk  # `chunk` can be made smaller later, but not larger
        weights = self.weights()
        if slots == "fit":
            memory = [memory_of(c, l, max_len, chunk) for l in range(c.layers)]
            fixed = sum(dtype.size_in_bytes * prod(shape) for dtype, shape in memory)
            fixed += chunk * self.working + sum(w.nbytes for w in weights.values())
            slots = fit(fixed, c.layers * sum(map(prod, expert_shapes(c))), c.experts, vram)
            log(f"{slots} of {c.experts} experts of each layer in VRAM, room for {max_len} tokens")
        super().__init__(c, slots or self.slots, max_len, chunk)
        with timed(log, "compiled"):
            self.compile(weights)
        # in RAM, not read from the disk word by word
        self.words = np.array(self.file.raw("token_embd.weight")[0])
        with timed(log, "experts loaded"):
            self.state = self.put(new_state(c.layers))
            self.load_weights(hosts)
            self.dev.synchronize()
        if keep is None:
            keep = spare_ram()
            log(f"{keep >> 20} MiB of RAM for other conversations")
        self.past = Conversations(self.dev, self.held, self.memory, c.near, c.window, keep)
        ctypes.CDLL(None).malloc_trim(0)  # gives back what compiling needed

    def build(self):
        """MAX's model with our parts put in, as a `Whole`."""
        raise NotImplementedError

    def weights(self):
        """All weights except the experts and the word table, under MAX's names."""
        raise NotImplementedError

    def expert_files(self, l):
        """The file's names of layer l's two expert matrices; the tensors of one matrix go one above the other."""
        raise NotImplementedError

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
        experts = [
            *(BufferType(U8, [self.slots, *s], GPU) for s in expert_shapes(c)),
            *(TensorType(U8, [c.experts, *s], DeviceRef.CPU()) for s in expert_shapes(c)),
        ]
        return [
            TensorType(F32, ["tokens", c.dim], GPU),
            TensorType(DType.uint32, [2], GPU),
            TensorType(DType.int64, [1], GPU),
            *(BufferType(*memory_of(c, l, self.max_len, self.spare), GPU) for l in range(c.layers)),
            BufferType(DType.int32, [c.layers, WIDTH], GPU),
            TensorType(F32, [1, 1], GPU),
            *experts * c.layers,
        ]

    def load_weights(self, hosts):
        """Makes the graph's inputs that stay the same from step to step: the experts and the memories."""
        self.pools = []
        experts = [b for l in range(self.c.layers) for part in self.experts(l, hosts) for b in part]
        self.memory = [self.new_kv(l) for l in range(self.c.layers)]
        self.inputs = [*self.memory, self.state, self.put(np.ones((1, 1), np.float32)), *experts]

    def warm_up(self):
        """Reads something of every size once: the largest first, so that MAX has its room before it records a single token."""
        for n in (self.chunk, 1):
            to_host(self.step([0] * n, 0)[1])
        self.forget()

    def new_kv(self, l):
        dtype, shape = memory_of(self.c, l, self.max_len, self.spare)
        return self.put(np.zeros([prod(shape) * dtype.size_in_bytes], np.uint8)).view(dtype, shape)

    def experts(self, l, hosts=None):
        """Layer l's empty slots in VRAM and all its experts in pinned RAM, both also added to `pools`."""
        host = (
            hosts[l]
            if hosts
            else [self.read_experts(*of) for of in zip(self.expert_files(l), expert_shapes(self.c))]
        )
        pool = [Buffer(U8, [self.slots, *h.shape[1:]], device=self.dev) for h in host]
        self.pools.append((pool, host))
        return pool, host

    def read_experts(self, names, shape):
        """One matrix of every expert of a layer, `shape` in bytes."""
        raw = [self.file.raw(name)[0] for name in names]
        host = pinned(self.dev, U8, [self.c.experts, *shape])
        into = host.to_numpy()

        def one(e):
            self.pack(np.concatenate([a[e] for a in raw]), into[e])

        with ThreadPoolExecutor(3) as work:
            list(work.map(one, range(self.c.experts)))
        raw.clear()  # so that nothing refers to the file's pages, and they can go
        for name in names:
            self.file.done_with(name)
        return host

    def look_up(self, ids):
        """The words' rows of the table, as float32."""
        return unpack(*split(self.words[np.array(ids)]))

    def new_inputs(self, ids, start):
        """The words' rows, where these tokens begin and end, and their position in the conversation.

        The rows are unpacked on the CPU: a few kilobytes, so the table need not be in VRAM.
        """
        rows = self.look_up(ids) * np.float32(self.words_scale)
        return rows, np.array([0, len(ids)], np.uint32), np.array([start], np.int64)
