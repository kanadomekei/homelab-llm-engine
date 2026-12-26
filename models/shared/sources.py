"""Which files of ours a model was prepared with, so that the CLI can say when they have changed."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXT = (
    "models/shared/tokens.py",
    "models/shared/gguf.py",
    "format/shared.json",
)  # make what turns text into tokens


def number_of(data):
    """The same for the same bytes only (FNV-1a), as in cli/src/prepare/prepared.rs."""
    number = 0xCBF29CE484222325
    for b in data:
        number = (number ^ b) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return f"{number:016x}"


def what_matters(code):
    """A program without empty lines and those that only say something to people. As in cli/src/prepare/prepared.rs."""
    lines = (line for line in code.split(b"\n") if line.strip() and not line.strip().startswith(b"#"))
    return b"".join(line + b"\n" for line in lines)


def numbers(paths):
    return {str(p): number_of(what_matters((ROOT / p).read_bytes())) for p in sorted(paths)}


def text_sources():
    return numbers(TEXT)


def model_sources():
    """The Python files that this program has loaded from models/, and all of kernels/, but not what only makes tokens."""
    loaded = {Path(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
    ours = {p for p in loaded if p.is_relative_to(ROOT / "models")} | set((ROOT / "kernels").rglob("*.mojo"))
    ours |= {ROOT / "models/__main__.py", ROOT / "format/shared.json"}
    return numbers({str(p.relative_to(ROOT)) for p in ours} - {"models/shared/tokens.py"})


def tools():
    """The lines of pixi.toml that say which Mojo and which MAX there are: what one version has compiled, another may not be able to run."""
    lines = (ROOT / "pixi.toml").read_text().splitlines()
    return "\n".join(line for line in lines if line.startswith(("mojo = ", "max = ")))
