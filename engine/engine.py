"""What every model shares: the GPU, single steps with a memory of the conversation, and writing text."""

import time
from contextlib import contextmanager
from itertools import pairwise
from typing import NamedTuple

import numpy as np
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession

from engine.bf16 import from_bf16
from engine.cache import OVERFLOW, TOTAL_MISS, TOTAL_NEED
from engine.conversations import common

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
    reused: int  # tokens at the prompt's beginning that were still in memory and not read again
    read_ms: float  # milliseconds to read one of the other tokens
    write_ms: float  # milliseconds to write one token, the first excepted
    hit_rate: float  # while writing


class Engine(Runtime):
    """One conversation at a time with one model. All experts stay in pinned RAM; `slots` per layer live in VRAM.

    A model's class builds `model` (*new_inputs, *inputs -> logits, likeliest token), `state` (the cache's, see cache.py),
    `inputs` (the inputs that stay the same) and `pools` (for each layer its slots in VRAM and its experts in RAM).
    """

    replays = True  # False: always hand the GPU its work anew
    reuses = True  # False: `write` always reads the whole prompt
    recorded = None  # the buffers of the recorded step, once there is one

    def __init__(self, config, slots, max_len, chunk):
        super().__init__()
        self.c, self.slots, self.max_len = config, slots, max_len
        self.chunk = chunk  # the most tokens read at once
        self.held = []  # the tokens whose keys and values are in memory, from position 0 on
        self.past = None  # a Conversations, for a model that can go back to other conversations

    def new_inputs(self, ids, start):
        """The graph's inputs that change with every step: here the tokens, and the position of the first."""
        return np.array(ids, np.int64), np.array([start], np.int64)

    def step(self, ids, start):
        """Returns the logits and the likeliest next token. Read them before the next call, and do not keep them: single tokens always use
        the same buffers, and those of many tokens hold on to all the working space of their step.

        MAX hands the GPU over a thousand pieces of work a token. For single tokens that is recorded once and then replayed in one go.
        A replay repeats whatever the CPU decided, so all that changes (the token, the position, the cache's state) must be in GPU memory.
        """
        assert 0 < len(ids) <= self.chunk and start + len(ids) <= self.max_len
        follows = start <= len(self.held)  # else there is a gap, and what comes after it cannot be reused
        del self.held[start:]  # these are overwritten
        if self.past:
            self.past.overwrite(start, start + len(ids))
        out = self.run(ids, start)
        if follows:
            self.held.extend(ids)
        return out

    def run(self, ids, start):
        new = [Buffer.from_numpy(a) for a in self.new_inputs(ids, start)]
        if len(ids) > 1 or not self.replays:
            self.dev.synchronize()  # only then can MAX use the last call's working space again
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
        rows, n, past = [], len(ids), self.past
        # the last few tokens apart, if the next question may go back to where they begin
        stop = max(n - past.tail, 0) if past else n
        for i, (a, b) in enumerate(pairwise(sorted({*range(0, n, self.chunk), stop, n}))):
            if past and a and (i % past.sparse == 0 or a == stop):
                past.wish(start + a)
            logits, token = map(to_host, self.step(ids[a:b], start + a))
            rows.append(logits)
        if past:
            past.wish(start + stop)
        return token.item(), np.concatenate(rows)

    def in_memory(self, ids):
        """How many tokens at the beginning of `ids` need not be read again. Never all: the last one gives the next token.

        A token's keys and values depend only on the tokens up to it, so they stay right as long as those are the same.
        """
        return self.past.find(ids)[0] if self.past else min(common(self.held, ids), len(ids) - 1)

    def recall(self, ids):
        """Like `in_memory`, and gets everything ready to read the rest of `ids`, the beginning of a new answer."""
        return self.past.recall(ids) if self.past else self.in_memory(ids)

    def forget(self):
        """Begins anew, as if nothing had been read."""
        self.held.clear()
        if self.past:
            self.past.forget()

    def stream(self, prompt, new, ends=(), choose=None):
        """Yields the tokens of the answer as they come: up to `new`, until one of `ends`.

        `choose` picks a token from the logits; without it, it is always the likeliest one.
        """
        reused = self.recall(prompt) if self.reuses else 0
        token, logits = self.prefill(prompt[reused:], reused)
        token = choose(logits[-1]) if choose else token
        yield token
        for at in range(len(prompt), min(len(prompt) + new - 1, self.max_len)):
            if token in ends:
                return
            logits, token = self.step([token], at)
            token = choose(to_host(logits)[-1]) if choose else to_host(token).item()
            yield token

    def write(self, prompt, new, ends=()):
        """The whole answer at once, with what it took."""
        reused, t = self.in_memory(prompt) if self.reuses else 0, time.perf_counter()
        answer = self.stream(prompt, new, ends)
        out = [next(answer)]
        read = time.perf_counter() - t
        before, t = self.counters(), time.perf_counter()
        out += answer
        ms = (time.perf_counter() - t) * 1e3 / max(len(out) - 1, 1)
        after = self.counters()
        hit = float(after.hit_rate(before)) if len(out) > 1 else float("nan")
        return Written(out, reused, read * 1e3 / (len(prompt) - reused), ms, hit)

    def counters(self):
        s = to_host(self.state)
        return Counters(*(s[:, k].sum() for k in (TOTAL_NEED, TOTAL_MISS, OVERFLOW)))
