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
    lines = [
        '"""Made by `pixi run agree` from the files in format/, which say what all this is. Change it there."""',
        "",
        f"comptime VERSION = {AGREED['prepared']}  # of prepared models",
        f"comptime ENGINE_SETTINGS = [{quoted(AGREED['engine_settings'])}]",
        *(f'comptime {name.upper()} = "{name}"  # a kind of memory' for name in AGREED["memories"]),
        *(f"comptime DELTA_{name.upper()} = {n}" for name, n in AGREED["delta"].items()),
        *(f"comptime SEEN_{name.upper()} = {n}" for name, n in AGREED["seen"].items()),
        f"comptime CACHE_STATE = {AGREED['cache_state']}  # numbers for each layer",
    ]
    return "\n".join(lines) + "\n"
