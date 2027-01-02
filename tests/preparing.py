"""Checks how models/ reads a model's file, with tiny files that are made up here, and how it finds out which files a kernel is made of.

Usage: pixi run test-preparing      It needs no GPU.
"""

import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from models import definition_of
from models.__main__ import header_number
from models.agreed import FORMS
from models.gguf.file import GGUF
from models.saving.about import about
from models.saving.sources import ROOT, imported, kernel_files, operations
from tests.unchanged import pretend_gpu

DIM, WIDE, HEADS, HEAD, EXPERTS, WORDS = 64, 96, 2, 32, 4, 32
failed = 0


def check(name, ok, seen=""):
    global failed
    failed += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {name}   {'' if ok else seen}")


def refused(what):
    """What it says when it stops, "" if it does not."""
    try:
        what()
    except SystemExit as problem:
        return str(problem)
    return ""


# Files


def gguf(path, settings, tensors):
    """Writes one. `tensors`: {name: (form, shape)}, plain numbers all 1, others all 0."""
    text = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()

    def value(v):
        if isinstance(v, list):
            return 9, struct.pack("<IQ", value(v[0])[0], len(v)) + b"".join(value(one)[1] for one in v)
        if isinstance(v, str):
            return 8, text(v)
        kind, code = {bool: (7, "?"), int: (4, "I"), float: (6, "f")}[type(v)]
        return kind, struct.pack("<" + code, v)

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(settings))
    for name, v in settings.items():
        kind, data = value(v)
        out += text(name) + struct.pack("<I", kind) + data
    weights = b""
    for name, (form, shape) in tensors.items():
        out += text(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape[::-1])
        out += struct.pack("<IQ", FORMS[form]["gguf"], len(weights))
        size = int(np.prod(shape)) // FORMS[form]["weights"] * FORMS[form]["bytes"]
        weights += np.ones(shape, np.float32).tobytes() if form == "f32" else bytes(size)
        weights += bytes(-len(weights) % 32)
    Path(path).write_bytes(out + bytes(-len(out) % 32) + weights)
    return path


def for_all(kind, layers, more):
    words = {"tokenizer.ggml.tokens": ["a"] * WORDS, "tokenizer.ggml.unknown": 1}
    sizes = {
        "block_count": layers,
        "embedding_length": DIM,
        "attention.layer_norm_rms_epsilon": 1e-6,
        "attention.head_count": HEADS,
        "expert_count": EXPERTS,
        "expert_used_count": 2,
        "expert_feed_forward_length": DIM,
        "feed_forward_length": WIDE,
    }
    return {"general.architecture": kind} | words | {f"{kind}.{k}": v for k, v in (sizes | more).items()}


def gemma(path, form="q4_0", joined=True):
    """One layer. `form`: of all matrices but the experts'. `joined`: whether the experts' first two matrices are one."""
    settings = for_all(
        "gemma4",
        1,
        {
            "attention.shared_kv_layers": 0,
            "embedding_length_per_layer_input": 0,
            "final_logit_softcapping": 30.0,
            "attention.sliding_window_pattern": [True],
            "attention.sliding_window": 1024,
            "attention.head_count_kv": [1],
            "attention.key_length": HEAD,
            "attention.key_length_swa": HEAD,
            "rope.freq_base": 1e6,
            "rope.freq_base_swa": 1e4,
            "rope.unknown": 1,
        },
    )
    norms = (
        "attn_norm post_attention_norm ffn_norm post_ffw_norm post_ffw_norm_1 pre_ffw_norm_2 post_ffw_norm_2"
    )
    small = {f"{name}.weight": [DIM] for name in norms.split()} | {
        "attn_q_norm.weight": [HEAD],
        "attn_k_norm.weight": [HEAD],
        "layer_output_scale.weight": [1],
        "ffn_gate_inp.scale": [DIM],
        "ffn_gate_inp.weight": [EXPERTS, DIM],
        "ffn_down_exps.scale": [EXPERTS],
        "unknown.weight": [DIM],
    }
    matrices = {
        "attn_q": [HEADS * HEAD, DIM],
        "attn_k": [HEAD, DIM],
        "attn_v": [HEAD, DIM],
        "attn_output": [DIM, HEADS * HEAD],
        "ffn_gate": [WIDE, DIM],
        "ffn_up": [WIDE, DIM],
        "ffn_down": [DIM, WIDE],
    }
    first = {"gate_up": 2 * DIM} if joined else {"gate": DIM, "up": DIM}
    experts = {f"ffn_{m}_exps": [EXPERTS, rows, DIM] for m, rows in (first | {"down": DIM}).items()}
    tensors = {
        "token_embd.weight": (form, [WORDS, DIM]),
        "output_norm.weight": ("f32", [DIM]),
        "rope_freqs.weight": ("f32", [HEAD // 2]),
    }
    tensors |= {f"blk.0.{name}": ("f32", shape) for name, shape in small.items()}
    tensors |= {f"blk.0.{name}.weight": (form, shape) for name, shape in matrices.items()}
    tensors |= {f"blk.0.{name}.weight": ("q4_0", shape) for name, shape in experts.items()}
    return gguf(path, settings, tensors)


def lfm(path, first, rest):
    """A layer that mixes, with one large MLP, and one with attention and experts. `first`: the form of the matrix that the definition looks
    at and of the one that must be like it, `rest`: that of the others."""
    settings = for_all(
        "lfm2moe",
        2,
        {
            "leading_dense_block_count": 1,
            "attention.head_count_kv": [0, 1],
            "rope.freq_base": 1e6,
            "shortconv.l_cache": 3,
            "expert_gating_func": 2,
        },
    )
    tensors = {"token_embd.weight": ("q8_0", [WORDS, DIM]), "token_embd_norm.weight": ("f32", [DIM])}
    for l in range(2):
        tensors |= {f"blk.{l}.{name}_norm.weight": ("f32", [DIM]) for name in ("attn", "ffn")}
    small = {
        "0.shortconv.conv.weight": [DIM, 3],
        "1.attn_q_norm.weight": [HEAD],
        "1.attn_k_norm.weight": [HEAD],
        "1.ffn_gate_inp.weight": [EXPERTS, DIM],
        "1.exp_probs_b.bias": [EXPERTS],
    }
    matrices = {
        "0.shortconv.in_proj": [3 * DIM, DIM],
        "0.shortconv.out_proj": [DIM, DIM],
        "0.ffn_down": [DIM, WIDE],
        "1.attn_q": [HEADS * HEAD, DIM],
        "1.attn_k": [HEAD, DIM],
        "1.attn_v": [HEAD, DIM],
        "1.attn_output": [DIM, HEADS * HEAD],
    }
    tensors |= {f"blk.{name}": ("f32", shape) for name, shape in small.items()}
    tensors |= {f"blk.{name}.weight": (rest, shape) for name, shape in matrices.items()}
    tensors |= {f"blk.0.ffn_{m}.weight": (first, [WIDE, DIM]) for m in ("gate", "up")}
    tensors |= {f"blk.1.ffn_{m}_exps.weight": ("q4_0", [EXPERTS, DIM, DIM]) for m in ("gate", "up", "down")}
    return gguf(path, settings, tensors)


def read(path):
    """A file's definition, and its weights as the graph wants them."""
    made = definition_of(path)(path)
    return made, made.read(made.whole())


def check_weights(folder):
    made, weights = read(gemma(f"{folder}/good.gguf"))
    check("a Gemma 4 in Q4_0 is read", weights["model.head.weight"].shape == (WORDS, DIM * 9 // 16))
    told = about(made, {}, 0, "")
    check("its experts' first two matrices are one", [len(m) for m in told.expert_files[0]] == [1, 1])
    unread = made.file.unread()
    check("what nobody has read is named", unread[1] == ["blk.*.unknown.weight (1)"], unread)
    check("settings too", {"gemma4.rope.unknown", "tokenizer.ggml.unknown"} <= {*unread[0]}, unread)
    check("but none that was read", "gemma4.block_count" not in unread[0], unread)

    made, _ = read(gemma(f"{folder}/apart.gguf", joined=False))
    told = about(made, {}, 0, "")
    check("or they are apart", [len(m) for m in told.expert_files[0]] == [2, 1], told.expert_files)

    why = refused(lambda: read(gemma(f"{folder}/q8.gguf", "q8_0")))
    check("one in Q8_0 is refused, and not read as Q4_0", "model.head.weight" in why, why)
    for first, rest, good in (("q4_0", "q4_0", True), ("q8_0", "q4_0", True), ("q4_0", "q8_0", False)):
        why = refused(lambda first=first, rest=rest: read(lfm(f"{folder}/lfm.gguf", first, rest)))
        ok = not why if good else "first.three.weight" in why and "another form" in why
        check(f"an LFM2.5 in {first} and then {rest} is {'read' if good else 'refused'}", ok, why)
    check("a name that is missing is said", "blk.7.x" in refused(lambda: made.file.raw("blk.7.x")))


def check_header(folder):
    """cli/src/prepare/gguf.rs has the same file and number."""
    path = gguf(f"{folder}/one.gguf", {"name": "one"}, {})
    check(
        "the number of a header", header_number(GGUF(path)) == "9677261d61768854", header_number(GGUF(path))
    )


# Imports


def check_imports(folder):
    root = Path(folder)
    for file in (
        "kernels/a.mojo",
        "kernels/b/__init__.mojo",
        "kernels/b/c.mojo",
        "kernels/b/d.mojo",
        "shared/e.mojo",
        "shared/f/__init__.mojo",
        "shared/f/g.mojo",
    ):
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        (root / file).touch()
    here = root / "kernels/b/here.mojo"

    def found(code):
        here.write_text(code)
        return " ".join(sorted(str(p.relative_to(root)) for p in imported(here, root)))

    for code, files in {
        "from std.math import exp\nimport extensibility\nimport max.gpu.primitives.warp as warp": "",
        "from .c import X, Y as Z": "kernels/b/c.mojo",
        "from ..a import *": "kernels/a.mojo",
        "from ..b.d import X": "kernels/b/d.mojo",
        "from . import c": "kernels/b/__init__.mojo kernels/b/c.mojo",
        "from shared.e import X": "shared/e.mojo",
        "from shared.f import X": "shared/f/__init__.mojo",
        "from shared.f.g import X": "shared/f/g.mojo",
        "from shared.f import (\n    X,  # one\n    g,\n)": "shared/f/__init__.mojo shared/f/g.mojo",
        "import shared.e as e, kernels.a": "kernels/a.mojo shared/e.mojo",
        "def f():\n    from .c import X": "kernels/b/c.mojo",
        '"""Notes:\nfrom .c import X"""\nvar x = "import y"  # import z': "",
    }.items():
        check(f"{code!r}", found(code) == files, found(code))
    for code in (
        "from .nowhere import X",
        "from elsewhere import X",
        "import elsewhere",
        "from shared import X",  # shared/ is no package here
        "x = 1; from .c import X",
        "from .c import \\\n    X",
    ):
        check(f"{code!r} stops everything", "here.mojo" in refused(lambda code=code: found(code)))
    # Every file but those that only say what a folder has: if this fails, a new way to write an import is overlooked
    files = {p for part in ("kernels", "shared") for p in (ROOT / part).rglob("*.mojo")}
    lost = {str(p.relative_to(ROOT)) for p in files - kernel_files(operations()) if p.name != "__init__.mojo"}
    check("the operations are made of all files in kernels/ and shared/", not lost, lost)


def main():
    pretend_gpu()
    with TemporaryDirectory() as folder:
        check_weights(folder)
        check_header(folder)
        check_imports(folder)
    print("FAIL" if failed else "OK")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
