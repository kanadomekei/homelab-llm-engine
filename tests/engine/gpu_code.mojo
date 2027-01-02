"""The GPU's machine code of our kernels, compiled as MAX does it for a graph, each into a file of its own. It needs no GPU.

tests/unchanged.py runs this and compares. Here are the settings that our models use, but of the many sizes of `product.linear`
only some: a new operation, form of weights or activation needs its line in `main`.

    gpu_code FOLDER
"""

from kernels.attention.chosen import _choose_kernel, _keys_kernel
from kernels.attention.delta import _end_kernel as _delta_end_kernel, _mix_kernel, _walk_kernel
from kernels.attention.hold import _hold_kernel
from kernels.attention.scores import ByDistance, Everything, OverChosen, Scores, WithSinks
from kernels.attention.turn import _turn_kernel
from kernels.device import FEW_ROWS, MANY_ROWS, _join_kernel, _kernel
from kernels.experts.join import _join_experts
from kernels.experts.lookup import _resolve_kernel
from kernels.experts.moe_steps import _moe_kernel
from kernels.experts.order import _order_kernel
from kernels.mixing.states import _down_kernel, _end_kernel, _gate_kernel as _mixing_gate_kernel, _states_kernel
from kernels.mixing.tokens import _tokens_kernel
from kernels.products.dense import _gate_kernel, _up_kernel
from kernels.products.linear import _linear_kernel
from kernels.products.mixer import _up_mix_kernel
from kernels.products.numbers import ActivationOf, Silu
from kernels.products.one_token import _round_kernel
from max.gpu.host import get_gpu_target
from shared.forms import FormOf
from std.compile import compile_info
from std.pathlib import Path
from std.sys import argv

comptime BF = DType.bfloat16
comptime F32 = DType.float32


struct Out:
    var folder: Path

    def __init__(out self, folder: Path):
        self.folder = folder

    def save[F: TrivialRegisterPassable, //, kernel: F](self, name: String) raises:
        var made = compile_info[kernel, emission_kind="object", target=get_gpu_target["sm_89"]()]()
        (self.folder / name).write_bytes(made.asm.as_bytes())

    # What each operation starts, for one token and for many

    def linear[FORM: StaticString, N: Int, K: Int](self) raises:
        comptime for MANY in [False, True]:
            self.save[_linear_kernel[BF, FormOf[FORM], MANY, N, K]](String(t"linear {FORM} {N} {K} {MANY}"))

    def dense[ACT: StaticString, FORM: StaticString, DIM: Int, FFN: Int](self) raises:
        self.linear[FORM, 2 * FFN, DIM]()
        self.linear[FORM, DIM, FFN]()
        self.save[_up_kernel[BF, FormOf[FORM], ActivationOf[ACT], 2 * FFN, DIM]](String(t"dense up {ACT} {FORM} {DIM} {FFN}"))
        self.save[_gate_kernel[BF, ActivationOf[ACT]]](String(t"dense gate {ACT}"))
        self.save[_round_kernel[BF, False, Silu, DIM]](String(t"round {DIM}"))

    def experts[ACT: StaticString, FORM: StaticString, K: Int, DIM: Int, FFN: Int](self) raises:
        comptime Act = ActivationOf[ACT]
        comptime for STAGE in range(3):
            comptime for MANY in [False, True]:
                self.save[_moe_kernel[BF, STAGE, Act, MANY, FormOf[FORM], K, DIM, FFN]](String(t"experts {ACT} {FORM} {K} {DIM} {FFN} {STAGE} {MANY}"))
        self.save[_round_kernel[BF, False, Silu, DIM]](String(t"round {DIM}"))
        self.save[_round_kernel[BF, True, Act, FFN]](String(t"round {ACT} {FFN}"))
        self.save[_join_experts[BF, K]](String(t"experts join {K}"))

    def attention[S: Scores, HEAD: Int, SHARE: Int, SCALED: Bool, KV: DType = BF](self, name: String) raises:
        comptime for ROWS in [16, FEW_ROWS, MANY_ROWS]:
            self.save[_kernel[S, HEAD, SHARE, SCALED, ROWS, KV]](String(t"attention {name} {HEAD} {SHARE} {SCALED} {KV} {ROWS}"))
        self.save[_join_kernel[S, HEAD]](String(t"attention join {name} {HEAD}"))

    def turn[HEAD: Int, BIASED: Bool, NORMED: Bool, VALUES: Bool, KV: DType = BF](self) raises:
        self.save[_turn_kernel[HEAD, BIASED, NORMED, VALUES, KV]](String(t"turn {HEAD} {BIASED} {NORMED} {VALUES} {KV}"))

    def states[Y: DType, DIM: Int, RANK: Int, CONTROLLED: Bool](self) raises:
        comptime for AT_ONCE in [1, 8]:
            self.save[_states_kernel[Y, DIM, RANK, AT_ONCE, CONTROLLED, CONTROLLED and AT_ONCE == 1]](String(t"states {Y} {DIM} {RANK} {CONTROLLED} {AT_ONCE}"))
        comptime if CONTROLLED:
            self.save[_down_kernel[DIM, RANK]](String(t"states down {DIM} {RANK}"))
            self.save[_mixing_gate_kernel[DIM, RANK]](String(t"states gate {DIM} {RANK}"))
            self.save[_end_kernel[Y, DIM, RANK]](String(t"states end {Y} {DIM} {RANK}"))

    def tokens[MOVING: Bool, ADDED: Bool](self) raises:
        self.save[_tokens_kernel[BF, 3, MOVING, ADDED]](String(t"tokens {MOVING} {ADDED}"))


def main() raises:
    var out = Out(Path(argv()[1]))

    out.linear["q4_0", 9216, 2816]()
    out.linear["q4_0", 3840, 8192]()
    out.linear["q8_0", 5120, 2880]()
    out.linear["q8_0", 256, 8192]()
    out.linear["q8_0", 248320, 2048]()
    out.dense["gelu", "q4_0", 2816, 2112]()
    out.dense["gelu", "q4_0", 3840, 15360]()
    out.dense["silu", "q4_0", 2048, 11776]()
    out.dense["silu", "q8_0", 2048, 512]()
    out.dense["silu", "q8_0", 2048, 11776]()

    out.experts["clamped", "mxfp4", 4, 2880, 2880]()
    out.experts["gelu", "q4_0", 8, 2816, 704]()
    out.experts["silu", "q4_0", 4, 2048, 1536]()
    out.experts["silu", "q4_k", 4, 2048, 1536]()
    out.experts["silu", "q4_k", 8, 2048, 512]()
    out.experts["situ", "nvfp4", 8, 2304, 1152]()
    out.experts["situ", "q8_0", 8, 2304, 1152]()
    out.save[_order_kernel]("experts order")
    out.save[_resolve_kernel]("experts resolve")

    out.attention[Everything, 64, 4, True]("everything")
    out.attention[Everything, 256, 2, False]("everything")
    out.attention[Everything, 256, 8, True]("everything")
    out.attention[Everything, 256, 8, True, DType.float8_e4m3fn]("everything")
    out.attention[Everything, 512, 8, False]("everything")
    out.attention[Everything, 512, 16, False]("everything")
    out.attention[WithSinks, 64, 8, True]("sinks")
    out.attention[OverChosen, 256, 8, True]("chosen")
    out.attention[ByDistance[16], 128, 3, True]("distance")
    out.turn[64, True, False, True]()
    out.turn[64, False, True, False]()
    out.turn[256, False, True, False]()
    out.turn[256, False, True, False, DType.float8_e4m3fn]()
    out.turn[256, False, True, True]()
    out.turn[512, False, True, True]()
    out.save[_hold_kernel[128, 16, BF]]("hold")
    out.save[_keys_kernel]("chosen keys")
    out.save[_choose_kernel]("chosen choose")
    out.save[_mix_kernel]("delta mix")
    out.save[_walk_kernel]("delta walk")
    out.save[_delta_end_kernel[False]]("delta end")
    out.save[_delta_end_kernel[True]]("delta end sigmoid")

    out.states[BF, 2304, 1, False]()
    out.states[F32, 2304, 1, False]()
    out.states[BF, 2304, 64, True]()
    out.states[F32, 2304, 64, True]()
    out.tokens[False, False]()
    out.tokens[False, True]()
    out.tokens[True, False]()
    out.save[_up_mix_kernel[4]]("up mix")
