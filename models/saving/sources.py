"""Which files of ours a model was prepared with, so that the CLI can say when they have changed."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXT = (
    "models/saving/tokens.py",
    "models/gguf/file.py",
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


NO_CODE = re.compile(r'"""[\s\S]*?"""|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|#.*')  # texts and notes
IMPORT = re.compile(r"^[ \t]*(?:from[ \t]+(\.*)([\w.]*)[ \t]+)?import[ \t]+(\([^)]*\)|[^\n;(\\]+)$", re.M)
NOT_OURS = "std", "max", "extensibility", "layout"  # they come with Mojo and MAX, whose versions `tools` has


def imported(path, root=ROOT):
    """The files of ours that a Mojo file takes something from. A way of writing it that is not known here stops everything: else a kernel
    could change, and nobody would say that the models with it are old."""
    code = NO_CODE.sub("", path.read_text())
    found = list(IMPORT.finditer(code))
    if len(found) != len(re.findall(r"\bimport\b", code)):
        raise SystemExit(f"{path} has an import that models/saving/sources.py cannot read")
    out = set()
    for dots, package, names in (one.groups() for one in found):
        names = [name.split()[0] for name in names.strip("() \t\n").split(",") if name.strip()]
        if package is None:  # import a.b, c as d
            wanted = [(root, name.split("."), []) for name in names]
        else:
            base = path.parents[len(dots) - 1] if dots else root
            wanted = [(base, package.split(".") if package else [], names)]
        for base, parts, names in wanted:
            if base == root and parts[:1] and parts[0] in NOT_OURS:
                continue
            place = base.joinpath(*parts)
            # what is taken from a folder can be a file in it
            places = [place / name for name in names if name != "*"] if place.is_dir() else []
            files = [file for file in map(file_of, [place, *places]) if file]
            if not file_of(place) or (base == root and parts[0] not in ("kernels", "shared")):
                raise SystemExit(f"{path} imports {place}, which models/saving/sources.py does not find")
            out.update(files)
    return out


def file_of(place):
    """Of a module or package."""
    return next((f for f in (place / "__init__.mojo", place.with_suffix(".mojo")) if f.exists()), None)


def operations():
    """{name: the file that registers it} of all operations in kernels/."""
    files = (ROOT / "kernels").rglob("*.mojo")
    return {name: p for p in files for name in re.findall(r'register\("(.*?)"\)', p.read_text())}


def kernel_files(names):
    """The files in kernels/ and shared/ that these operations are made of: those that register them, and what these take from others."""
    files = operations()
    found, todo = set(), [files[name] for name in names]
    while todo:
        p = todo.pop()
        if p in found:
            continue
        found.add(p)
        todo += imported(p)
    return found


def model_sources(names):
    """What a graph with the operations of these names was made from: the Python files that this program has loaded from models/, but not what
    only makes tokens, and the operations' own files."""
    loaded = {Path(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
    ours = {p for p in loaded if p.is_relative_to(ROOT / "models")} | kernel_files(names)
    ours |= {ROOT / "models/__main__.py", ROOT / "format/shared.json", ROOT / "format/weights.json"}
    return numbers({str(p.relative_to(ROOT)) for p in ours} - {"models/saving/tokens.py"})


def tools():
    """The lines of pixi.toml that say which Mojo and which MAX there are: what one version has compiled, another may not be able to run."""
    lines = (ROOT / "pixi.toml").read_text().splitlines()
    return "\n".join(line for line in lines if line.startswith(("mojo = ", "max = ")))
