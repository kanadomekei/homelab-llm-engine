"""The operations in kernels/, as the parts of a layer call them, and a few small ones put together from MAX's.

They take and give tensors. In a parameter named `BufferValue` they also write.
"""

from pathlib import Path
from typing import Sequence

import numpy as np
from max import functional as F
from max.dtype import DType
from max.graph import BufferValue, DeviceRef, TensorType, TensorValue, ops

from models.agreed import AGREED

ROOT = Path(__file__).resolve().parents[2]
KERNELS = [ROOT / "kernels"]  # the custom GPU operations a graph must list
BF, F16, F32 = DType.bfloat16, DType.float16, DType.float32
I8, U8, U16 = DType.int8, DType.uint8, DType.uint16
GPU = DeviceRef.GPU()


used = set()  # the operations in kernels/ that a graph was made with so far, by name


def custom(name, values, out_types, **parameters):
    """One of the operations in kernels/, for tensors that stay as they are."""
    used.add(name)
    return [y.tensor for y in ops.custom(name, GPU, values, out_types, parameters=parameters)]


def changing(name, values, out_types, **parameters):
    """The same for one that also changes what it is given."""
    used.add(name)
    return [y.tensor for y in ops.inplace_custom(name, GPU, values, out_types, parameters=parameters)]


def number(value, dtype=DType.uint32):
    """A setting that the CPU passes to a custom operation."""
    return ops.constant(value, dtype, device=DeviceRef.CPU())


def on_gpu(start):
    """The position of the first new token, as our operations want it."""
    return ops.reshape(start.to(GPU), [1])


def nothing():
    """For an input that an operation does not look at this time."""
    return ops.constant(np.zeros((1, 1), np.float32), F32, device=GPU)


# Products. Their input and their result are in bfloat16; `out` is what the result becomes


@F.functional
def product(x: TensorValue, matrix: TensorValue, form, out):
    """The product of x and a packed matrix (`packed`), whose weights are in the given form."""
    n, k = int(matrix.shape[0]), int(x.shape[1])
    types = [TensorType(BF, [x.shape[0], n], GPU)]
    return custom("product.linear", [x.cast(BF), matrix], types, FORM=form, N=n, K=k)[0].cast(out)


@F.functional
def dense(x: TensorValue, gate_up: TensorValue, down: TensorValue, act, form):
    """An MLP with a gate: `gate_up` holds the gate's matrix above the other one."""
    dim, ffn = int(x.shape[1]), int(gate_up.shape[0]) // 2
    sizes = {"ACT": act, "FORM": form, "DIM": dim, "FFN": ffn}
    return custom("product.dense", [x.cast(BF), gate_up, down], [TensorType(BF, x.shape, GPU)], **sizes)[
        0
    ].cast(F32)


# Mixtures, for Inkling


@F.functional
def together(states: Sequence[TensorValue]):
    """[tokens, states, dim], as `mix_states` wants it."""
    return ops.stack(list(states), axis=1)


@F.functional
def mix_states(
    x: TensorValue,
    states: TensorValue,
    asked: TensorValue,
    norm: TensorValue,
    eps,
    *,
    with_x=True,
    control: Sequence[TensorValue] | None = None,
    out=BF,
    asks=1,
):
    """For every token a mixture of its `states` [tokens, states, dim] and, `with_x`, of x: each by how much it is like `asked` [1, dim].
    Then a norm with the weights `norm` [1, dim].

    `control`: (bank, asked_bank [1, dim], down, gain, forget), what to mix in of another pass's states. See kernels/mixing/states.mojo.
    With `asks` 3 it gives three mixtures, for which `control` has three of everything but the bank, one above the other. `asked` and
    `norm` have three rows or, if they are the same for all, one.
    """
    rank = int(control[2].shape[0]) // asks if control else 1
    more = control or [nothing()] * 5
    return custom(
        {1: "mixing.states", 3: "mixing.states_for_three"}[asks],
        [x, states, asked, norm, *more, number(int(with_x)), number(eps, F32)],
        [TensorType(out, x.shape, GPU)] * asks,
        **{"Y": out, "DIM": int(x.shape[1]), "RANK": rank, "CONTROLLED": bool(control)},
    )


@F.functional
def mix_tokens(
    x: TensorValue,
    memory: BufferValue,
    weight: TensorValue,
    start: TensorValue,
    at,
    head=0,
    added: TensorValue | None = None,
):
    """x mixed with that of the tokens before, which `memory` has from place `at` on. `weight` [numbers, tokens]: the token's own last.
    With `head`, x has more for every `head` numbers: what to add to `weight` for this token, its own first.
    `added` is added to the result.
    """
    dim, past = int(weight.shape[0]), int(weight.shape[1]) - 1
    more = nothing() if added is None else added
    return changing(
        "mixing.tokens",
        [x, memory, weight, on_gpu(start), more, number(at), number(head or 1)],
        [TensorType(F32, [x.shape[0], dim], GPU)],
        **{"X": x.dtype, "PAST": past, "MOVING": bool(head), "ADDED": added is not None},
    )[0]


# Attention


def rope_frequencies(theta, head_dim):
    return 1.0 / theta ** (np.arange(0, head_dim, 2) / head_dim)


@F.functional
def turn(
    qkv: TensorValue,
    kv: BufferValue,
    start: TensorValue,
    heads,
    freq,
    window=0,
    size=1,
    bias: TensorValue | None = None,
    norms: TensorValue | None = None,
    norm_values=True,
):
    """From the product with the attention's matrices, [tokens, all heads], to the queries [tokens, heads, head_dim].

    The keys and values go into the memory (see `attend`). `bias` is added first. `norms` [2 * head_dim + 1]: the weights of the
    queries' and keys' RMS norm, and its epsilon; `norm_values`: the values get one without weights. Then queries and keys are turned by position as in `rope`.
    """
    d = 2 * len(freq)
    speed = ops.constant(np.append(freq, size).astype(np.float32), F32, device=GPU)
    return changing(
        "attention.turn",
        [qkv, kv, bias if bias is not None else norms, speed, on_gpu(start), number(int(window > 0))],
        [TensorType(BF, [qkv.shape[0], heads, d], GPU)],
        **{"HEAD": d, "BIASED": bias is not None, "NORMED": norms is not None, "VALUES": norm_values},
    )[0]


@F.functional
def hold(
    mixed: TensorValue,
    keys: TensorValue,
    values: TensorValue,
    kv: BufferValue,
    start: TensorValue,
    heads,
    away,
    weights: TensorValue,
    limits: TensorValue,
    window=0,
):
    """What `turn` does, for queries that are held within a length and not turned. Returns them and what they ask of distances, [tokens,
    heads, away]. `mixed`: the queries, what they ask, and perhaps more. `weights` and `limits`: see kernels/attention/hold.mojo.
    """
    n, d = mixed.shape[0], int(kv.shape[3])
    return changing(
        "attention.hold",
        [mixed, keys, values, kv, weights, limits, on_gpu(start), number(int(window > 0))],
        [TensorType(BF, [n, heads, d], GPU), TensorType(F32, [n, heads, away], GPU)],
        **{"HEAD": d, "AWAY": away},
    )


# So many positions have a bit in what `choose` gives, and so many a number
SEEN_BLOCK, SEEN_NUMBER = (AGREED["seen"][name] for name in ("block", "number"))


@F.functional
def choose(x: TensorValue, memory: BufferValue, extra: TensorValue, freq, start: TensorValue, budget):
    """Which blocks of earlier positions each new token looks at, for `attend`. See kernels/attention/chosen.mojo."""
    n, positions = x.shape[0], memory.shape[1]
    speed = ops.constant(np.asarray(freq, np.float32), F32, device=GPU)
    types = [TensorType(U16, [n, (positions + SEEN_NUMBER - 1) // SEEN_NUMBER], GPU)]
    return changing("attention.choose", [x, memory, extra, speed, on_gpu(start), number(budget)], types)[0]


@F.functional
def attend(
    q: TensorValue,
    kv: BufferValue,
    start: TensorValue,
    window=0,
    scaled=True,
    sinks: TensorValue | None = None,
    seen: TensorValue | None = None,
    asks: TensorValue | None = None,
    table: TensorValue | None = None,
):
    """Attention over the positions in use only (the last `window` of them, if given), read straight from the memory. Gives every
    token's heads side by side, [tokens, heads * head_dim].

    With a window, the memory may be shorter than the conversation: it is used in a circle.
    `sinks` [heads]: each head's score for looking at nothing. `seen`: from `choose`, if a token does not see everything.
    `asks` from `hold`, and `table` [distances, away]: their product is added to the scores. `sinks` is then [tokens, heads].
    """
    (n, heads, d), kv_heads = q.shape, int(kv.shape[2])
    name, more, sizes = "attention.step", [number(window)], {}
    if asks is not None:
        name, more = "attention.step_by_distance", [sinks, asks, table, *more]
        sizes = {"AWAY": int(table.shape[1])}
    elif sinks is not None:
        name, more = "attention.step_with_sinks", [sinks, *more]
    elif seen is not None:
        name, more = "attention.step_over_chosen", [seen]
    sizes |= {"HEAD": int(d), "SHARE": int(heads) // kv_heads, "SCALED": scaled}
    y = changing(name, [q, kv, on_gpu(start), *more], [TensorType(BF, q.shape, GPU)], **sizes)[0]
    return ops.reshape(y, [n, int(heads) * int(d)])


@F.functional
def with_gate(mixed: TensorValue, y: TensorValue, at):
    """The attention's result `y`, each number as much as its gate says. `mixed` has the gates from column `at` on."""
    gate = mixed[:, at : at + int(y.shape[1])]
    return (y.cast(F32) * ops.sigmoid(gate.cast(F32))).cast(BF)


# Memories of fixed size


@F.functional
def mix_with_last(x: TensorValue, weight: TensorValue, memory: BufferValue, start: TensorValue, past, step=1):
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


@F.functional
def delta(
    x: TensorValue,
    memory: BufferValue,
    mix: TensorValue,
    extra: TensorValue,
    start: TensorValue,
    sigmoid=False,
):
    """Linear attention, from the product with the layer's first matrix to the input of its last one. See kernels/attention/delta.mojo."""
    types = [TensorType(BF, [x.shape[0], DELTA_HEADS * DELTA_HEAD], GPU)]
    return changing("delta.step", [x, memory, mix, extra, on_gpu(start)], types, SIGMOID=sigmoid)[0]


# Several rows of numbers for each token, for Qwen4


@F.functional
def mixer_up_mix(normed: TensorValue, down: TensorValue, up: TensorValue, rows):
    """silu(down / rows), times the packed 8-bit matrix `up`, and of that the sigmoid: how much of each of the `rows` is in their mean."""
    types = [TensorType(F32, [normed.shape[0], int(normed.shape[1]) // rows], GPU)]
    return custom("mixer.up_mix", [normed, down, up], types, ROWS=rows)[0]


# Experts


@F.functional
def cached_experts(
    x: TensorValue,
    weight: TensorValue,
    index: TensorValue,
    state: BufferValue,
    layer,
    slots: Sequence[BufferValue],
    experts: Sequence[TensorValue],
    beside: Sequence[TensorValue],
    *,
    act,
    form,
    out,
):
    """The experts of a layer: computes with those already in VRAM while the missing ones arrive.

    `index` and `weight` [tokens, k] say which experts each token uses, and how much. `slots` are the two matrices' places in VRAM,
    `experts` all of them in RAM. `act` is what goes between an expert's matrices, `form` that of the weights. `beside`: what the form
    has besides the weights for each matrix, see shared/forms/.
    """
    x, k = x.cast(BF), int(weight.shape[1])
    many, dim, ffn = int(experts[0].shape[0]), int(x.shape[1]), int(slots[0].shape[1]) // 2
    index = ops.reshape(index, [-1]).cast(DType.int32)
    rows = index.shape[0]
    # MAX's `moe_create_indices` does the same, but from MAX 27.1 on it gives another order: that made wrong answers without an error
    sorted_by = [TensorType(DType.uint32, [n], GPU) for n in (rows, many + 1, rows)]
    order, starts, restore = custom("expert_cache.order", [index], sorted_by)
    y = changing(
        "expert_cache.moe",
        [x, order, starts, state, *slots, *experts, *beside, number(layer)],
        [TensorType(BF, [rows, dim], GPU)],
        **{"ACT": act, "FORM": form, "K": k, "DIM": dim, "FFN": ffn},
    )[0]
    types = [TensorType(BF, x.shape, GPU)]
    return custom("expert_cache.join", [y, restore, weight], types, K=k)[0].cast(out)
