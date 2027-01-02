"""The forms of weights. All that Mojo knows about a form is in its file here: how a GGUF file has it (`Blocks`), how the engine lays it out in
RAM (`Blocks.pack`), and how the kernels read that (`Weights`).

What a new form for experts needs, if every 32 weights have a scale:

1. format/weights.json: GGUF's number, the size of a block, and the form in which the kernels read it. If that is a new one, too, also its
   16 weights' bytes in format/shared.json (`kernel_forms`).
2. Here: its `Blocks`, in FILES. And if the kernels read it as it is and not in 8 bits, its `Weights`, in PACKED.
3. format/families.json: the families whose experts may have it.
4. models/gguf/forms.py: UNPACK, and PACK for `pixi run layers`. If it has numbers beside its weights (BESIDE), models/graph/modules.py, too.
5. The checks: `meant` in tests/engine/test_packing.mojo. For new `Weights` also `plain` and `weights` in test_kernels.mojo, lines in
   gpu_code.mojo, and `random_matrix` in tests/operations/experts.py.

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

comptime PACKED = TypeList.Of[Trait=Weights, Signed4, Float4, Blocks4, Halves4, Whole8]()
"""All forms that the kernels read."""
comptime FILES = TypeList.Of[Trait=Blocks, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, MXFP4, NVFP4]()
"""All forms that GGUF files have and the engine reads."""

comptime KINDS = len(FILES)
comptime BlocksOf[i: Int]: Blocks = FILES[i]
"""For `comptime for i in range(KINDS)`."""

comptime FormOf[name: StaticString]: Weights = PACKED[_known[name]()]
"""By its NAME. With one that is not in PACKED, nothing compiles."""


def _place(name: StringSpan) -> Int:
    """Which one in PACKED it is, or -1."""
    comptime for i in range(len(PACKED)):
        if PACKED[i].NAME == name:
            return i
    return -1


def _known[name: StaticString]() -> Int:
    comptime assert _place(name) >= 0, String("there is no form of weights with the name ", name)
    return _place(name)


def bytes_of_16(name: StringSpan) -> Int:
    """Of 16 weights with their scales, in a form that the kernels read. 0 if they do not know it."""
    comptime for i in range(len(PACKED)):
        if PACKED[i].NAME == name:
            return _packed(16, PACKED[i].BITS)
    return 0


struct Form(TrivialRegisterPassable):
    """What the engine has to know of a form in GGUF files: how many weights are in a block, its bytes, and the form that the kernels get them in."""

    var weights: Int
    var bytes: Int
    var read_as: StaticString

    def __init__(out self, weights: Int, bytes: Int, read_as: StaticString):
        self.weights = weights
        self.bytes = bytes
        self.read_as = read_as


def form_of(kind: Int) raises -> Form:
    """By GGUF's number."""
    comptime for i in range(KINDS):
        comptime B = BlocksOf[i]
        if kind == B.GGUF:
            return Form(B.WEIGHTS, B.BYTES, B.Packed.NAME)
    raise Error("weights of GGUF type ", kind, " are not known here")
