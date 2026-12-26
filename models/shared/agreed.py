"""What Python, Mojo and Rust must mean in the same way: format/shared.json."""

import json
from pathlib import Path

AGREED = json.loads((Path(__file__).resolve().parents[2] / "format/shared.json").read_text())


def numbered(kind):
    """The numbers of things that have one by their place in a list."""
    return range(len(AGREED[kind]))
