"""Comparisons that several tests make."""

import numpy as np

from engine.cache import OWNER
from engine.engine import to_host


def agreement(logits, top):
    """Our logits for one step against llama.cpp's likeliest tokens [(token, log-probability)...].

    Returns whether our first choice is the same, how far our log-probabilities are off on average, over the tokens that
    llama.cpp gives more than 0.1%, and by how much its first choice leads its second.
    """
    p = logits.astype(np.float64)
    p -= p.max()
    p -= np.log(np.exp(p).sum())
    ids, want = np.array([t[0] for t in top]), np.array([t[1] for t in top])
    likely = want > -7
    return p.argmax() == ids[0], np.abs(p[ids] - want)[likely].mean(), want[0] - want[1]


def good_enough(same, off):
    """The mark for a pass: more than 95% the same first choice, and less than 0.1 off."""
    return bool(np.mean(same) > 0.95 and np.mean(off) < 0.1)


def cache_contents(state, pools):
    """Compares the matrices the copies left in VRAM with the originals in RAM. Returns how many there are, and how many differ."""
    owners, held, wrong = to_host(state), 0, 0
    for l, (pool, hosts) in enumerate(pools):
        for in_vram, in_ram in zip(pool, hosts):
            in_vram, in_ram = to_host(in_vram), to_host(in_ram)
            for slot, owner in enumerate(owners[l, OWNER : OWNER + len(in_vram)]):
                if owner:
                    held += 1
                    wrong += not np.array_equal(in_vram[slot], in_ram[owner - 1])
    return held, wrong


def relative_error(got, want):
    """Stops the test at NaN or infinity: max(0, nan) is 0, so a test that keeps the largest error would pass."""
    error = np.linalg.norm(got - want) / np.linalg.norm(want)
    assert np.isfinite(error), (
        f"not a number: ours {np.isfinite(got).all()}, expected {np.isfinite(want).all()}"
    )
    return error
