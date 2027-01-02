"""Checks how models/ finds out which files a kernel is made of.

Usage: pixi run test-preparing      It needs no GPU.
"""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from models.saving.sources import ROOT, imported, kernel_files, operations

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
    with TemporaryDirectory() as folder:
        check_imports(folder)
    print("FAIL" if failed else "OK")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
