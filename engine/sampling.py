"""Picks the next token by chance, the likelier the oftener."""

import numpy as np

# where a model's file does not say what suits it; the same as llama.cpp's
USUAL = {"temperature": 0.8, "top_k": 40, "top_p": 0.95, "min_p": 0.05}


def usual(meta):
    """What a GGUF file recommends for its model."""
    names = {"temperature": "temp"}
    found = {k: meta.get(f"general.sampling.{names.get(k, k)}") for k in USUAL}
    if all(v is None for v in found.values()):
        return USUAL
    return {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0} | {
        k: v for k, v in found.items() if v is not None
    }


def sampler(temperature, top_k=0, top_p=1.0, min_p=0.0, seed=None):
    """A function that picks a token from the logits, or None if there is no chance in it: then it is always the likeliest.

    The lower the temperature, the likelier the likeliest. Of the others only these stay: the `top_k` likeliest (0: all), as many as
    together reach `top_p`, and those at least `min_p` times as likely as the likeliest.
    """
    if temperature == 0 or top_p == 0 or top_k == 1:
        return None
    rng = np.random.default_rng(seed)
    least = max(
        np.log(min_p) if min_p else -np.inf, -20.0
    )  # e**-20: all 200,000 of them together would not matter

    def choose(logits):
        best = logits.max()
        for depth in (
            -3.0,
            -6.0,
            -12.0,
            least,
        ):  # sorting them all would take longer than the GPU's work for a token
            near = np.flatnonzero(logits > best + max(depth, least) * temperature)
            if top_k and len(near) >= top_k:
                break
        if len(near) == 0:
            return int(logits.argmax())
        p = logits[near].astype(np.float64) / temperature
        p = np.exp(p - p.max())
        if top_k or top_p < 1:
            order = np.argsort(-p)[: top_k or None]
            near, p = near[order], p[order]
            reached = np.cumsum(p)
            enough = np.searchsorted(reached, top_p * reached[-1]) + 1
            near, p = near[:enough], p[:enough]
        reached = np.cumsum(p)
        return int(near[np.searchsorted(reached, rng.random() * reached[-1], side="right")])

    return choose
