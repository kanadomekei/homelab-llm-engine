"""Conversations that make way for another one go to RAM, and come back from there instead of being read again.

A token's keys and values depend only on the tokens up to it, so whatever two conversations have in common needs reading once. Moving
8,000 tokens takes about 15 ms, reading them again more than a second.

Layers that see only the last `window` tokens keep little more than those, in a circle. To go back further, the engine leaves return
points: the window before a position, saved to RAM just before new tokens would overwrite it.

Layers with linear attention have a memory of fixed size that every token changes: a window of 0 positions. They go on only from where
they are, or from a return point. The next question often begins a little before the end of the last one (the template's words that start
an answer are not repeated), so the engine makes a stop there, `tail` tokens before the end, and leaves one.
"""

from dataclasses import dataclass, replace
from math import prod

import numpy as np

from engine.cache import pinned

SLACK = 32  # the next question may write the last one's end differently, so a return point reaches back a little further
TAIL = (
    4  # tokens that start an answer and may be missing or different later, for layers with linear attention
)
LEAST = 256  # a conversation that would lose fewer tokens than this is not worth a move


def common(a, b):
    """How many tokens at the beginning are the same."""
    n = min(len(a), len(b))
    differ = np.flatnonzero(np.asarray(a[:n]) != np.asarray(b[:n]))
    return int(differ[0]) if len(differ) else n


@dataclass
class Span:
    """The layers with a window, from position `first` to `end`, in RAM."""

    first: int
    end: int
    layers: dict

    def back_to(self, position, window):
        """The latest position up to `position` that these layers can go on from, or None."""
        at = min(position, self.end)
        return at if self.first == 0 or at >= self.first + window else None


@dataclass
class Kept:
    """A whole conversation in RAM. `layers` are those that see everything."""

    tokens: np.ndarray
    layers: dict
    spans: list


def size(buffers):
    return sum(b.dtype.size_in_bytes * prod(b.shape) for b in buffers)


class Conversations:
    """`held` is the engine's list of the tokens in VRAM, `memory` the layers' keys and values [2, positions, heads, head_dim], or
    one row of numbers for linear attention. `near`: which layers have a window (or a memory of fixed size, then `window` is 0)."""

    def __init__(self, dev, held, memory, near, window, limit):
        self.dev, self.held, self.memory, self.window = dev, held, memory, window
        self.limit = limit  # bytes of RAM; 0 keeps nothing
        self.near = [l for l in range(len(memory)) if near[l]]
        self.far = [l for l in range(len(memory)) if not near[l]]
        self.fixed = bool(self.near) and memory[self.near[0]].rank == 1
        self.tail = TAIL if self.fixed and limit else 0
        self.circle = 0 if self.fixed else min((memory[l].shape[1] for l in self.near), default=0)
        window_size = size([memory[l] for l in self.near])
        if not self.fixed:
            window_size = window_size * window // max(self.circle, 1)
        self.sparse = 1 + 32 * window_size // max(
            limit, 1
        )  # long prompts get a return point every so many reads
        self.oldest = 0  # the first position that the layers with a window still have
        self.asked = 0  # where the last question ended
        self.wishes = set()  # positions worth going back to
        self.spans, self.kept = (
            [],
            [],
        )  # this conversation's return points; the other conversations, the last used at the end

    # Between VRAM and RAM

    def copy(self, l, first, end, host, skip=0, back=False):
        """Layer l's positions from `first` to `end`, to or from `host`'s positions from `skip` on."""
        kv = self.memory[l]
        if kv.rank == 1:
            kv.inplace_copy_from(host) if back else host.inplace_copy_from(kv)
            return
        while first < end:
            at = first % kv.shape[1]
            n = min(end - first, kv.shape[1] - at)
            for i in range(2):  # keys, values
                here, there = kv[i, at : at + n, :, :], host[i, skip : skip + n, :, :]
                here.inplace_copy_from(there) if back else there.inplace_copy_from(here)
            first, skip = first + n, skip + n

    def save(self, layers, first, end):
        """New buffers in RAM with these layers' positions. Makes room first."""
        held = lambda b: b.shape if b.rank == 1 else [2, end - first, *b.shape[2:]]
        kinds = {l: (self.memory[l].dtype, held(self.memory[l])) for l in layers}
        self.make_room(sum(dtype.size_in_bytes * prod(shape) for dtype, shape in kinds.values()))
        hosts = {l: pinned(self.dev, *kind) for l, kind in kinds.items()}
        for l, host in hosts.items():
            self.copy(l, first, end, host)
        return hosts

    def make_room(self, new):
        """Forgets the conversations used longest ago, then return points that lie close together, until `new` bytes fit."""

        def full():
            all_of = [b for k in self.kept for b in k.layers.values()]
            all_of += [b for s in self.every_span() for b in s.layers.values()]
            return size({id(b): b for b in all_of}.values()) + new > self.limit

        if not full():
            return
        self.dev.synchronize()  # copies may be under way
        while self.kept and full():
            self.kept.pop(0)
        while len(self.spans) > 1 and full():
            ends = [0, *(s.end for s in self.spans)]
            gaps = [b - a for a, b in zip([0, *ends], ends[1:] + ends[-1:])]
            self.spans.pop(int(np.argmin(gaps[1:])))

    def forget(self):
        """Everything but what is in VRAM, which the next step at position 0 overwrites."""
        self.dev.synchronize()
        self.spans, self.kept, self.wishes, self.asked = [], [], set(), 0

    def every_span(self):
        return [*self.spans, *(s for k in self.kept for s in k.spans)]

    # Going back

    def can_return_to(self, position):
        return max(position - self.window, 0) >= self.oldest or not self.near

    def points(self, same, tokens, spans, now):
        """(position, span) for every way to go on from the first `same` tokens. No span: the layers are in VRAM as they must be."""
        if now and self.can_return_to(same) or not self.near:
            yield same, None
        for s in spans:
            at = s.back_to(same, self.window)
            if at is not None:
                yield at, s

    def find(self, ids):
        """How many tokens at the beginning of `ids` need no reading, and where they are: (tokens, conversation or None, span or None)."""
        ids, best = np.asarray(ids), (0, None, None)
        most = len(ids) - 1  # the last token is always read, as it gives the next one
        for kept in (None, *reversed(self.kept)):
            tokens, spans = (kept.tokens, kept.spans) if kept else (self.held, self.spans)
            same = min(common(tokens, ids), most)
            for at, span in self.points(same, tokens, spans, kept is None):
                if at > best[0]:
                    best = at, kept, span
        return best

    def recall(self, ids):
        """Brings back what is known of `ids`, and returns how many tokens that is. The next step must start there."""
        at, kept, span = self.find(ids)
        same = common(self.held, np.asarray(ids))
        # what a model thought is left out of its next question: such an end is not worth keeping, another conversation is
        if len(self.held) - same >= LEAST and same < self.asked - SLACK:
            self.keep()
        if kept:
            for l, host in kept.layers.items():
                self.copy(l, 0, at, host, back=True)
            self.held[:] = kept.tokens[:at].tolist()
            self.spans, self.wishes = list(kept.spans), set()
            self.kept.sort(key=lambda k: k is kept)
        if span:
            first = max(at - self.window, 0)
            for l, host in span.layers.items():
                self.copy(l, first, at, host, first - span.first, back=True)
            self.oldest = first
        self.asked = len(ids)
        return at

    def keep(self):
        """Saves the conversation in VRAM to RAM."""
        n, tokens = len(self.held), np.array(self.held)
        far = sum(size([self.memory[l]]) // self.memory[l].shape[1] for l in self.far)
        near = size([self.memory[l] for l in self.near])
        back = self.asked if self.asked <= n and self.can_return_to(self.asked) else n
        first = max(back - self.window - SLACK, self.oldest, 0)
        if n * far + (near if self.fixed else (n - first) * near // max(self.circle, 1)) > self.limit:
            return
        self.kept = [
            k for k in self.kept if common(k.tokens, tokens) < len(k.tokens)
        ]  # older states of the same one
        spans = list(self.spans)
        if self.near:
            spans.append(Span(first, n, self.save(self.near, first, n)))
        self.kept.append(Kept(tokens, self.save(self.far, 0, n), spans))

    # While the engine reads and writes

    def wish(self, position):
        """`position` is one that a later question may go back to."""
        self.wishes.add(position)

    def overwrite(self, start, end):
        """Called before the positions from `start` to `end` are written."""
        assert not self.fixed or start in (0, self.oldest), "linear attention cannot go on from there"
        if start == 0:
            self.oldest = 0
        self.wishes = {p for p in self.wishes if p <= start}
        self.spans = [
            replace(s, end=min(s.end, start))
            for s in self.spans
            if s.back_to(start, self.window) is not None and start
        ]
        oldest = max(self.oldest, end - self.circle) if self.near else 0
        for p in sorted(p for p in self.wishes if max(p - self.window - SLACK, 0) < oldest):
            self.wishes.discard(p)
            if p and self.limit and self.can_return_to(p):
                first = max(p - self.window - SLACK, self.oldest, 0)
                self.spans.append(Span(first, p, self.save(self.near, first, p)))
        self.oldest = oldest
