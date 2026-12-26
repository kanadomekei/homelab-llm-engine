"""Which files of ours a model was prepared with, so that the CLI can say when they have changed."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def number_of(data):
    """The same for the same bytes only (FNV-1a), as in cli/src/prepared.rs."""
    number = 0xCBF29CE484222325
    for b in data:
        number = (number ^ b) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return f"{number:016x}"


def sources():
    """The Python files that this program has loaded from models/, and all of kernels/."""
    loaded = {Path(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
    ours = {p for p in loaded if p.is_relative_to(ROOT / "models")} | set((ROOT / "kernels").rglob("*.mojo"))
    ours.add(ROOT / "models/__main__.py")
    return {str(p.relative_to(ROOT)): number_of(p.read_bytes()) for p in sorted(ours)}


def tools():
    """The lines of pixi.toml that say which Mojo and which MAX there are: what one version has compiled, another may not be able to run."""
    lines = (ROOT / "pixi.toml").read_text().splitlines()
    return "\n".join(line for line in lines if line.startswith(("mojo = ", "max = ")))
