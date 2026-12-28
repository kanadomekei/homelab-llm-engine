"""What Python, Mojo and Rust must mean in the same way: the files in format/."""

import json
from pathlib import Path

FORMAT = Path(__file__).resolve().parents[1] / "format"
AGREED = json.loads((FORMAT / "shared.json").read_text())
FORMS = json.loads((FORMAT / "weights.json").read_text())  # of weights in GGUF files
FAMILIES = json.loads((FORMAT / "families.json").read_text())  # by general.architecture


def numbered(kind):
    """The numbers of things that have one by their place in a list."""
    return range(len(AGREED[kind]))
