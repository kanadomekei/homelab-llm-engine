"""What Python, Mojo and Rust must mean in the same way: the files in format/. Python and Rust read them. Mojo cannot read a file while it
compiles, so `pixi run agree` writes the files of `in_mojo` from them, and `pixi run check` compares."""

import json
from pathlib import Path

FORMAT = Path(__file__).resolve().parents[1] / "format"
AGREED = json.loads((FORMAT / "shared.json").read_text())
ENGINE = json.loads((FORMAT / "engine.json").read_text())  # what has nothing to do with prepared models
FORMS = json.loads((FORMAT / "weights.json").read_text())  # of weights in GGUF files
FAMILIES = json.loads((FORMAT / "families.json").read_text())  # by general.architecture


def in_mojo():
    """{file: its text}, all that the engine and the kernels need. A change in shared/ makes prepared models old, so what only the engine
    wants to know is in a file of its own."""
    quoted = lambda names: ", ".join(f'"{name}"' for name in names)
    made = '"""Made by `pixi run agree` from the files in format/, which say what all this is. Change it there."""'
    shared = [
        f"comptime VERSION = {AGREED['prepared']}  # of prepared models",
        *(f'comptime {name.upper()} = "{name}"  # a kind of memory' for name in AGREED["memories"]),
        *(f"comptime DELTA_{name.upper()} = {n}" for name, n in AGREED["delta"].items()),
        *(f"comptime SEEN_{name.upper()} = {n}" for name, n in AGREED["seen"].items()),
        f"comptime CACHE_STATE = {AGREED['cache_state']}  # numbers for each layer",
    ]
    engine = [f"comptime SETTINGS = [{quoted(ENGINE['settings'])}]"]
    files = {"shared/agreed.mojo": shared, "engine/front/agreed.mojo": engine}
    return {FORMAT.parent / file: "\n".join([made, "", *lines]) + "\n" for file, lines in files.items()}
