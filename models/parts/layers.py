"""Pieces of a layer that do not depend on the model, as MAX graph operations."""

from pathlib import Path

import numpy as np
from max.dtype import DType
from max.graph import DeviceRef, TensorType, ops

from models.agreed import AGREED, numbered

ROOT = Path(__file__).resolve().parents[2]
KERNELS = [ROOT / "kernels"]  # the custom GPU operations a graph must list
BF, F16, F32 = DType.bfloat16, DType.float16, DType.float32
I8, U8, U16 = DType.int8, DType.uint8, DType.uint16
GPU = DeviceRef.GPU()
SILU, GELU, CLAMPED, SITU = numbered("activations")  # an expert's
Q4_0, MXFP4, Q4_K, NVFP4, Q8_0 = numbered("weights")  # the forms of the experts' weights


used = set()  # the names of our operations that a graph has got so far


def custom(name, **about):
    """One of the operations in kernels/."""
    used.add(name)
    return ops.custom(name, **about)


def changing(name, **about):
    """The same for one that also changes what it is given."""
    used.add(name)
    return ops.inplace_custom(name, **about)


def number(value, dtype=DType.uint32):
    """A setting that the CPU passes to a custom operation."""
    return ops.constant(value, dtype, device=DeviceRef.CPU())


# Products


def linear_8(x, whole, scale):
    """The product of x and a matrix with 8-bit weights and one scale for every 32 of them."""
    out = [TensorType(BF, [x.shape[0], whole.shape[0]], GPU)]
    sizes = {"N": int(whole.shape[0]), "K": int(x.shape[1])}
    return custom("product.linear", device=GPU, values=[x, whole, scale], parameters=sizes, out_types=out)[
        0
    ].tensor


def linear_4(x, packed):
    """The same with 4-bit weights and their scales in one matrix (gguf.pack)."""
    unused = ops.constant(np.zeros((1, 1), np.float16), F16, device=GPU)
    out = [TensorType(BF, [x.shape[0], packed.shape[0]], GPU)]
    sizes = {"N": int(packed.shape[0]), "K": int(x.shape[1])}
    return custom("product.linear", device=GPU, values=[x, packed, unused], parameters=sizes, out_types=out)[
        0
    ].tensor


def dense_4(x, gate_up, down, act):
    """An MLP with a gate, with packed 4-bit weights: `gate_up` holds the gate's matrix above the other one."""
    n, dim = x.shape[0], int(x.shape[1])
    return custom(
        "product.dense",
        device=GPU,
        values=[x, gate_up, down],
        parameters={"ACT": act, "DIM": dim, "FFN": int(down.shape[1]) // 9 * 16},
        out_types=[TensorType(BF, [n, dim], GPU)],
    )[0].tensor


# Mixtures, for Inkling


def nothing():
    """For an input that an operation does not look at this time."""
    return ops.constant(np.zeros((1, 1), np.float32), F32, device=GPU)


def mix_states(x, states, asked, norm, eps, *, with_x=True, control=None, out=BF, asks=1):
    """For every token a mixture of its `states` [tokens, states, dim] and, `with_x`, of x: each by how much it is like `asked` [1, dim].
    Then a norm with the weights `norm` [1, dim].

    `control`: (bank, asked_bank [1, dim], down, gain, forget), what to mix in of another pass's states. See kernels/mixing/states.mojo.
    With `asks` 3 it gives three mixtures, for which `control` has three of everything but the bank, one above the other. `asked` and
    `norm` have three rows or, if they are the same for all, one.
    """
    none = nothing()
    bank, asked_bank, down, gain, forget = control or [none] * 5
    rank = int(down.shape[0]) // asks if control else 1
    made = custom(
        {1: "mixing.states", 3: "mixing.states_for_three"}[asks],
        device=GPU,
        values=[
            x,
            states,
            asked,
            norm,
            bank,
            asked_bank,
            down,
            gain,
            forget,
            number(int(with_x)),
            number(eps, F32),
        ],
        parameters={"Y": out, "DIM": int(x.shape[1]), "RANK": rank, "CONTROLLED": bool(control)},
        out_types=[TensorType(out, x.shape, GPU)] * asks,
    )
    return [one.tensor for one in made]


def mix_tokens(x, memory, weight, start, at, head=0, added=None):
    """x mixed with that of the tokens before, which `memory` has from place `at` on. `weight` [numbers, tokens]: the token's own last.
    With `head`, x has more for every `head` numbers: what to add to `weight` for this token, its own first.
    `added` is added to the result.
    """
    dim, past = int(weight.shape[0]), int(weight.shape[1]) - 1
    first = ops.reshape(start.to(GPU), [1])
    more = nothing() if added is None else added
    return changing(
        "mixing.tokens",
        device=GPU,
        values=[x, memory, weight, first, more, number(at), number(head or 1)],
        parameters={"X": x.dtype, "PAST": past, "MOVING": bool(head), "ADDED": added is not None},
        out_types=[TensorType(F32, [x.shape[0], dim], GPU)],
    )[0].tensor


# Attention


def rope_frequencies(theta, head_dim):
    return 1.0 / theta ** (np.arange(0, head_dim, 2) / head_dim)


def turn(qkv, kv, start, heads, freq, window=0, size=1, bias=None, norms=None, norm_values=True):
    """From the product with the attention's matrices, [tokens, all heads], to the queries [tokens, heads, head_dim].

    The keys and values go into the memory (see `store`). `bias` is added first. `norms` [2 * head_dim + 1]: the weights of the
    queries' and keys' RMS norm, and its epsilon; `norm_values`: the values get one without weights. Then queries and keys are turned by position as in `rope`.
    """
    d = 2 * len(freq)
    extra = bias if bias is not None else norms
    speed = ops.constant(np.append(freq, size).astype(np.float32), F32, device=GPU)
    return changing(
        "attention.turn",
        device=GPU,
        values=[qkv, kv, extra, speed, ops.reshape(start.to(GPU), [1]), number(int(window > 0))],
        parameters={
            "HEAD": d,
            "BIASED": bias is not None,
            "NORMED": norms is not None,
            "VALUES": norm_values,
        },
        out_types=[TensorType(BF, [qkv.shape[0], heads, d], GPU)],
    )[0].tensor


def hold(mixed, keys, values, kv, start, heads, away, weights, limits, window=0):
    """What `turn` does, for queries that are held within a length and not turned. Returns them and what they ask of distances, [tokens,
    heads, away]. `mixed`: the queries, what they ask, and perhaps more. `weights` and `limits`: see kernels/attention/hold.mojo.
    """
    n, d = mixed.shape[0], int(kv.shape[3])
    made = changing(
        "attention.hold",
        device=GPU,
        values=[
            *(mixed, keys, values, kv, weights, limits),
            ops.reshape(start.to(GPU), [1]),
            number(int(window > 0)),
        ],
        parameters={"HEAD": d, "AWAY": away},
        out_types=[TensorType(BF, [n, heads, d], GPU), TensorType(F32, [n, heads, away], GPU)],
    )
    return [one.tensor for one in made]


def choose(x, memory, extra, freq, start, budget):
    """Which blocks of earlier positions each new token looks at, for `attend`. See kernels/attention/chosen.mojo."""
    n, positions = x.shape[0], memory.shape[1]
    speed = ops.constant(np.asarray(freq, np.float32), F32, device=GPU)
    return changing(
        "attention.choose",
        device=GPU,
        values=[x, memory, extra, speed, ops.reshape(start.to(GPU), [1]), number(budget)],
        out_types=[TensorType(U16, [n, (positions + 63) // 64], GPU)],
    )[0].tensor


def attend(q, kv, start, window=0, scaled=True, sinks=None, seen=None, asks=None, table=None):
    """Attention over the positions in use only (the last `window` of them, if given), read straight from the memory.

    With a window, the memory may be shorter than the conversation (see `store`).
    `sinks` [heads]: each head's score for looking at nothing. `seen`: from `choose`, if a token does not see everything.
    `asks` from `hold`, and `table` [distances, away]: their product is added to the scores. `sinks` is then [tokens, heads].
    """
    (_, heads, d), kv_heads = q.shape, int(kv.shape[2])
    name, more, sizes = "attention.step", [number(window)], {}
    if asks is not None:
        name, more = "attention.step_by_distance", [sinks, asks, table, *more]
        sizes = {"AWAY": int(table.shape[1])}
    elif sinks is not None:
        name, more = "attention.step_with_sinks", [sinks, *more]
    if seen is not None:
        name, more = "attention.step_over_chosen", [seen]
    return changing(
        name,
        device=GPU,
        values=[q, kv, ops.reshape(start.to(GPU), [1]), *more],
        parameters={"HEAD": int(d), "SHARE": int(heads) // kv_heads, "SCALED": scaled} | sizes,
        out_types=[TensorType(BF, q.shape, GPU)],
    )[0].tensor


def with_gate(mixed, y, at):
    """The attention's result `y`, each number as much as its gate says. `mixed` has the gates from column `at` on."""
    return (y.cast(F32) * ops.sigmoid(mixed[:, at:].cast(F32))).cast(BF)


# Memories of fixed size


def mix_with_last(x, weight, memory, start, past, step=1):
    """Mixes each token's numbers with the same ones of tokens before it: 0, `step`, 2 * `step` ... `past` tokens ago.

    `weight` [numbers, past / step + 1]: how much of each, its own token's last. `memory`: x of the `past` tokens before these. At
    `start` 0 there are none.
    """
    n, dim = x.shape[0], int(x.shape[1])
    begun = ops.greater(start.to(memory.device), ops.constant(0, start.dtype, device=memory.device))
    before = ops.reshape(ops.buffer_load(memory), [past, dim]) * begun.cast(F32)
    all = ops.concat([before, x], axis=0)
    shifted = (all[(slice(i, i - past if i < past else None), n), :] for i in range(0, past + 1, step))
    out = sum(rows * weight[:, i] for i, rows in enumerate(shifted))
    ops.buffer_store(memory, ops.reshape(all[-past:], [past * dim]))
    return out


DELTA_HEADS, DELTA_KEYS, DELTA_HEAD = (AGREED["delta"][name] for name in ("heads", "keys", "head"))
DELTA_MIXED = (2 * DELTA_KEYS + DELTA_HEADS) * DELTA_HEAD  # a token's queries, keys and values
DELTA_IN = DELTA_MIXED + DELTA_HEADS * DELTA_HEAD + 2 * DELTA_HEADS
DELTA_MEMORY = (
    DELTA_HEADS * DELTA_HEAD**2 + 3 * DELTA_MIXED
)  # one matrix a head, and the last three tokens' numbers


def delta(x, memory, mix, extra, start, sigmoid=False):
    """Linear attention, from the product with the layer's first matrix to the input of its last one. See kernels/attention/delta.mojo."""
    n = x.shape[0]
    return changing(
        "delta.step",
        device=GPU,
        values=[x, memory, mix, extra, ops.reshape(start.to(GPU), [1])],
        parameters={"SIGMOID": sigmoid},
        out_types=[TensorType(BF, [n, DELTA_HEADS * DELTA_HEAD], GPU)],
    )[0].tensor


def mixer_up_mix(normed, down, weight, scale, rows):
    """Fused Mixer epilogue: silu(down / rows) -> up projection -> sigmoid -> weighted mean over `rows`."""
    n, dim = normed.shape[0], int(normed.shape[1]) // rows
    return custom(
        "mixer.up_mix",
        device=GPU,
        values=[normed, down, weight, scale],
        parameters={"ROWS": rows},
        out_types=[TensorType(F32, [n, dim], GPU)],
    )[0].tensor


# Experts


def by_expert(index, experts):
    """Sorts rows by the expert that each one is for: the rows in that order, where each expert's begin [experts + 1], and where each row went.

    MAX's `moe_create_indices` does the same, but from MAX 27.1 on it gives another order: that made wrong answers without an error.
    """
    rows = index.shape[0]
    out = [TensorType(DType.uint32, [n], GPU) for n in (rows, experts + 1, rows)]
    made = custom("expert_cache.order", device=GPU, values=[index.cast(DType.int32)], out_types=out)
    return [one.tensor for one in made]


def moe_while_copying(x, weight, index, l, state, pools, hosts, biases, c, act=SILU, form=Q4_0):
    """The experts of layer `l`: computes with those already in VRAM while the missing ones arrive.

    `index` and `weight` [tokens, k] say which experts each token uses, and how much. `pools` are the two matrices' slots in
    VRAM, `hosts` all their experts in RAM. `act` is what goes between an expert's matrices. `form` is that of 4-bit weights.
    `biases` are the two matrices', and only read with MXFP4. With NVFP4 they are the number that multiplies each expert's products.
    """
    order, starts, restore = by_expert(ops.reshape(index, [-1]), c.experts)
    rows = order.shape[0]
    y = changing(
        "expert_cache.moe",
        device=GPU,
        values=[x, order, starts, state, *pools, *hosts, *biases, number(l)],
        parameters={"ACT": act, "FORM": form, "K": c.k, "DIM": c.dim, "FFN": int(pools[0].shape[1]) // 2},
        out_types=[TensorType(BF, [rows, c.dim], GPU)],
    )[0].tensor
    return custom(
        "expert_cache.join",
        device=GPU,
        values=[y, restore, weight],
        parameters={"K": c.k},
        out_types=[TensorType(BF, x.shape, GPU)],
    )[0].tensor
