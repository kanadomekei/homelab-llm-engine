"""The forms of weights. All that Mojo knows about a form is in its file here: how a GGUF file has it (`Blocks`), how the engine lays it out in
RAM (`Blocks.pack`), and how the kernels read that (`Weights`). A new one needs its two structs, a place in `FormOf` and
in `BlocksOf`, and a line in format/weights.json.

A matrix of [n, k] is laid out as all its weights, row by row, then all its scales. Every 32 weights are a group with a scale of its own, and
in 4 bits 16 weights take 9 bytes. `scales` points to the scales.

GGUF's Q2_K, Q3_K and Q6_K have a scale for every 16 weights. The products would have to change for them: one instruction takes 32 at once. So
Q6_K, Q5_K and IQ4_NL are brought to 8 bits.
"""

from .form import ADDED, Blocks, Group, NOTHING, Scales, TIMES, Weights, _packed
from .fp4 import Float4, Halves4, MXFP4, NVFP4
from .q4_0 import IQ4_NL, Q4_0, Signed4
from .q4_k import Blocks4, Q4_K, Q5_K
from .q8_0 import Q6_K, Q8_0, Whole8

comptime FormOf[name: StaticString]: Weights = Signed4 if name == "q4_0" else Float4 if name == "mxfp4" else Blocks4 if name == "q4_k" else Halves4 if name == "nvfp4" else Whole8
"""By the names in format/weights.json. An operation asks `known_form` first."""

comptime KINDS = 8
comptime BlocksOf[i: Int]: Blocks = Q4_0 if i == 0 else Q8_0 if i == 1 else Q4_K if i == 2 else Q5_K if i == 3 else Q6_K if i == 4 else IQ4_NL if i == 5 else MXFP4 if i == 6 else NVFP4
"""All of the files' forms, for `comptime for i in range(KINDS)`."""


def known_form(name: StringSpan) -> Bool:
    return name == "q4_0" or name == "mxfp4" or name == "q4_k" or name == "nvfp4" or name == "q8_0"
