"""What every model shares: the GPU, single steps with a memory of the conversation, and writing text."""

import time
from contextlib import contextmanager
from typing import NamedTuple

import numpy as np
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession

from engine.bf16 import from_bf16
from engine.cache import OVERFLOW, TOTAL_MISS, TOTAL_NEED

BF = DType.bfloat16


def to_host(buffer):
    """A buffer as a NumPy array; bfloat16 becomes float32. Waits for the GPU."""
    if buffer.dtype == BF:
        return from_bf16(buffer.view(DType.uint16).to(CPU()).to_numpy())
    return buffer.to(CPU()).to_numpy()


@contextmanager
def timed(log, what):
    t = time.time()
    yield
    log(f"{what} in {time.time() - t:.0f}s")


class Runtime:
    """The GPU, and what puts data and work on it."""

    def __init__(self):
        self.dev = Accelerator()
        self.session = InferenceSession(devices=[self.dev])

    def load(self, graph):
        return self.session.init(self.session.compile(graph))

    def put(self, a):
        return Buffer.from_numpy(np.ascontiguousarray(a)).to(self.dev)

    def put_bf16(self, a):
        """`a` holds bfloat16 numbers as uint16."""
        return Buffer.from_numpy(np.ascontiguousarray(a)).view(BF).to(self.dev)


class Counters(NamedTuple):
    """What the expert cache has done so far, added up over the layers."""

    needed: int  # experts asked for
    copied: int  # of these, copied from RAM
    refused: int  # calls that needed more experts than there are slots

    def hit_rate(self, before):
        """The share that needed no copy since the counters read `before`."""
        return 1 - (self.copied - before.copied) / (self.needed - before.needed)


class Written(NamedTuple):
    tokens: list
    read_ms: float  # milliseconds to read one token of the prompt
    write_ms: float  # milliseconds to write one token, the first excepted
    hit_rate: float  # while writing


class Engine(Runtime):
    """One conversation with one model. All experts stay in pinned RAM; `slots` per layer live in VRAM.

    A model's class builds `model` (*new_inputs, *inputs -> logits, likeliest token), `state` (the cache's, see cache.py),
    `inputs` (the inputs that stay the same) and `pools` (for each layer its slots in VRAM and its experts in RAM).
    """

    replays = True  # False: always hand the GPU its work anew
    recorded = None  # the buffers of the recorded step, once there is one

    def __init__(self, config, slots, max_len, chunk):
        super().__init__()
        self.c, self.slots, self.max_len = config, slots, max_len
        self.chunk = chunk  # the most tokens read at once

    def new_inputs(self, ids, start):
        """The graph's inputs that change with every step: here the tokens, and the position of the first."""
        return np.array(ids, np.int64), np.array([start], np.int64)

    def step(self, ids, start):
        """Returns the logits and the likeliest next token. Read them before the next call: single tokens always use the same buffers.

        MAX hands the GPU over a thousand pieces of work a token. For single tokens that is recorded once and then replayed in one go.
        A replay repeats whatever the CPU decided, so all that changes (the token, the position, the cache's state) must be in GPU memory.
        """
        assert 0 < len(ids) <= self.chunk and start + len(ids) <= self.max_len
        new = [Buffer.from_numpy(a) for a in self.new_inputs(ids, start)]
        if len(ids) > 1 or not self.replays:
            return self.model.execute(*(b.to(self.dev) for b in new), *self.inputs)
        if self.recorded:
            for old, b in zip(self.recorded[0], new):
                old.inplace_copy_from(b)
        else:
            mine = [b.to(self.dev) for b in new]
            self.recorded = mine, self.model.capture(1, *mine, *self.inputs)
        mine, out = self.recorded
        self.model.replay(1, *mine, *self.inputs)
        return out

    def prefill(self, ids, start=0):
        """Feeds the prompt in chunks; returns the likeliest next token and the logits of every chunk, joined."""
        rows = []
        for a in range(0, len(ids), self.chunk):
            logits, token = self.step(ids[a : a + self.chunk], start + a)
            rows.append(to_host(logits))
        return token, np.concatenate(rows)

    def write(self, prompt, new, ends=()):
        """Answers a prompt with up to `new` tokens, always the likeliest one, until one of `ends`."""
        t = time.perf_counter()
        out = [to_host(self.prefill(prompt)[0]).item()]
        read = time.perf_counter() - t
        before, t = self.counters(), time.perf_counter()
        while len(out) < new and out[-1] not in ends and len(prompt) + len(out) < self.max_len:
            out.append(to_host(self.step(out[-1:], len(prompt) + len(out) - 1)[1]).item())
        ms = (time.perf_counter() - t) * 1e3 / max(len(out) - 1, 1)
        after = self.counters()
        hit = float(after.hit_rate(before)) if len(out) > 1 else float("nan")
        return Written(out, read * 1e3 / len(prompt), ms, hit)

    def counters(self):
        s = to_host(self.state)
        return Counters(*(s[:, k].sum() for k in (TOTAL_NEED, TOTAL_MISS, OVERFLOW)))
