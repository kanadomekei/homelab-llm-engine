"""What Python, Mojo and Rust must mean in the same way: the files in format/. Python and Rust read them. Mojo cannot read a file while it
compiles, so `pixi run agree` writes shared/agreed.mojo from them, and `pixi run check` compares."""

import json
from pathlib import Path

FORMAT = Path(__file__).resolve().parents[1] / "format"
AGREED = json.loads((FORMAT / "shared.json").read_text())
FORMS = json.loads((FORMAT / "weights.json").read_text())  # of weights in GGUF files
FAMILIES = json.loads((FORMAT / "families.json").read_text())  # by general.architecture
MOJO = FORMAT.parent / "shared/agreed.mojo"


def in_mojo():
    """All of it that the engine and the kernels need."""
    quoted = lambda names: ", ".join(f'"{name}"' for name in names)
    forms = [
        f for f in FORMS.values() if "experts" in f
    ]  # the others are plain numbers, which the engine does not read
    lines = [
        '"""Made by `pixi run agree` from the files in format/, which say what all this is. Change it there."""',
        "",
        f"comptime VERSION = {AGREED['prepared']}  # of prepared models",
        f"comptime ENGINE_SETTINGS = [{quoted(AGREED['engine_settings'])}]",
        *(f'comptime {name.upper()} = "{name}"  # a kind of memory' for name in AGREED["memories"]),
        *(f"comptime DELTA_{name.upper()} = {n}" for name, n in AGREED["delta"].items()),
        f"comptime CACHE_STATE = {AGREED['cache_state']}  # numbers for each layer",
        "",
        "",
        "def bytes_of_16(form: StringSpan) -> Int:",
        '    """Of 16 weights with their scales, in a form that the kernels read. 0 if they do not know it."""',
        *(f'    if form == "{name}":\n        return {n}' for name, n in AGREED["kernel_forms"].items()),
        "    return 0",
        "",
        "",
        "struct Form(TrivialRegisterPassable):",
        '    """A form of weights in GGUF files: how many are in a block, its bytes, and the form that the kernels get them in."""',
        "",
        "    var weights: Int",
        "    var bytes: Int",
        "    var read_as: StaticString",
        "",
        "    def __init__(out self, weights: Int, bytes: Int, read_as: StaticString):",
        "        self.weights = weights",
        "        self.bytes = bytes",
        "        self.read_as = read_as",
        "",
        "",
        "def form_of(kind: Int) raises -> Form:",
        '    """By GGUF\'s number."""',
        *(
            f'    if kind == {f["gguf"]}:\n        return Form({f["weights"]}, {f["bytes"]}, "{f["experts"]}")'
            for f in forms
        ),
        '    raise Error("weights of GGUF type ", kind, " are not known here")',
    ]
    return "\n".join(lines) + "\n"
