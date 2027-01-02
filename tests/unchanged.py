"""Whether what goes to the GPU is still what it was: every prepared model's graph, and the machine code of our kernels. It needs no GPU.

Usage: pixi run test-unchanged [NAME...] [weights] [again]

    NAME      only these: a part of a model's name, or "kernels"
    weights   also every model's weights as the engine gets them (not its experts). It takes up to three minutes and 2 to 8 GB of RAM for each model
    again     the new state is right: record it

The first time, it records (data/cases/NAME/graph.txt and weights.txt, data/cases/kernels.txt). After that, a change that is only for people,
such as another name or a function of its own, leaves all as it is. A change that is meant to do something shows here where it does; whether
it is right, only the checks with numbers can say. Another version of MAX or Mojo changes nearly everything.

What it does not see: the part of an operation that runs on the CPU, and the settings that tests/engine/gpu_code.mojo does not name.
"""

import difflib
import json
import os
import re
import struct
import subprocess
import sys
import zlib
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from max import driver

from models import definition_of
from models.saving.about import about
from models.saving.sources import ROOT, tools

CASES, KERNELS = ROOT / "data/cases", "kernels"
MOST = 20  # lines that are shown
failed = []


def number(data):
    return f"{zlib.crc32(data):08x}"


def compare(name, path, lines, again):
    """With what was recorded, or records it."""
    lines = [tools().replace("\n", "  "), *lines]
    new = ROOT / "data/tests/unchanged" / path.relative_to(CASES)
    new.unlink(missing_ok=True)
    before = path.read_text().splitlines() if path.exists() else None
    if before == lines:
        print(f"OK    {name}: {len(lines) - 1} lines as before")
        return
    if before is None or again:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
        print(
            f"NEW   {name}: recorded, {'nothing was compared' if before is None else 'in place of the old state'}"
        )
        return
    failed.append(name)
    new.parent.mkdir(parents=True, exist_ok=True)
    new.write_text("\n".join(lines) + "\n")
    # a line more gives all values after it other numbers, which would hide what has changed
    plain = [[re.sub(r"%\w+(:\d+)?(#\d+)?", "%", line) for line in some] for some in (before, lines)]
    both = plain if plain[0] != plain[1] else (before, lines)
    changed = [
        d
        for d in difflib.unified_diff(*both, n=0, lineterm="")
        if d[0] in "+-" and d[:3] not in ("---", "+++")
    ]
    print(
        f"FAIL  {name}: {len(changed)} lines differ. Before and now: {path.relative_to(ROOT)} {new.relative_to(ROOT)}"
    )
    for line in changed[:MOST]:
        print("     ", line[:1000])


# Graphs


def pretend_gpu():
    """MAX then takes our GPU as there without looking. The real one may be in use."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    driver.set_virtual_device_api("cuda")
    driver.set_virtual_device_target_arch("sm_89")
    driver.set_virtual_device_count(1)


def model_files():
    """{name: file} of all prepared models. None for a file that is in none of the folders."""
    said = ROOT / "data/model_folder"
    folders = said.read_text().splitlines() if said.exists() else []
    names = sorted({p.parents[1].name for p in (ROOT / "data/prepared").glob("*/*/ready.json")})
    return {
        name: next((p for f in folders if f for p in Path(f).rglob(f"{name}.gguf")), None) for name in names
    }


def graph_of(made, whole):
    """The graph line by line, and what the engine is told besides."""
    text = str(made.traced(whole).graph.module.mlir_module)
    told = asdict(about(made, {}, 0, ""))
    return [
        *re.sub(r",? ?_kernel_library_paths = \[.*?\]", "", text).splitlines(),
        *(
            f"{key}: {line}"
            for key, value in told.items()
            for line in json.dumps(value, indent=0).splitlines()
        ),
    ]


def weights_of(made, whole):
    for name, a in made.read(whole).items():
        yield f"{name} {a.dtype} {[*a.shape]} {number(memoryview(np.ascontiguousarray(a)).cast('B'))}"


# Kernels


def what_runs(file):
    """Of a compiled kernel, what the GPU gets: its instructions, its constants, how much memory its threads share, and how it is to be started.
    Not the names, nor what is for a debugger."""
    data = file[file.index(b"\x7fELF") :]
    (at,), (count, names) = struct.unpack_from("<Q", data, 40), struct.unpack_from("<HH", data, 60)
    heads = [struct.unpack_from("<IIQQQQ", data, at + 64 * i) for i in range(count)]
    out = b""
    for name, kind, _, _, start, size in heads:
        name = data[heads[names][4] + name :].split(b"\0", 1)[0]
        part = re.match(rb"\.text\.|\.nv\.(constant\d*|shared|info)\.", name)
        if part:
            out += b"%s %d " % (part[0], size)
            out += b"" if kind == 8 else data[start : start + size]  # 8: shared memory, which has only a size
    assert b".text." in out
    return out


def forgotten():
    """The kernels that an operation starts and tests/engine/gpu_code.mojo does not know."""
    code = (ROOT / "tests/engine/gpu_code.mojo").read_text()
    known = {
        (place, name.split(" as ")[0])
        for place, some in re.findall(r"^from ([\w.]+) import (.*)", code, re.M)
        for name in some.split(", ")
    }
    files = {p: p.read_text() for p in (ROOT / "kernels").rglob("*.mojo")}
    started = {name for text in files.values() for name in re.findall(r"enqueue_function\[(\w+)", text)}
    for path, text in files.items():
        place = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        for name in started.intersection(re.findall(r"^def (\w+)", text, re.M)):
            if not any(name == other and place.startswith(whole) for whole, other in known):
                yield f"{place}.{name}"


def check_kernels(again):
    with TemporaryDirectory() as out:
        subprocess.run(["mojo", "run", "-I", ROOT, ROOT / "tests/engine/gpu_code.mojo", out], check=True)
        lines = [f"{p.name}: {number(what_runs(p.read_bytes()))}" for p in sorted(Path(out).iterdir())]
    compare(KERNELS, CASES / "kernels.txt", lines, again)
    for name in forgotten():
        failed.append(f"{name} is not in tests/engine/gpu_code.mojo")


def main(args):
    again, weights = "again" in args, "weights" in args
    wanted = [a.lower() for a in args if a not in ("again", "weights")]
    files = model_files()
    pretend_gpu()
    chosen = [n for n in (KERNELS, *files) if not wanted or any(w in n.lower() for w in wanted)]
    if not chosen:
        raise SystemExit(f"there is none of these; there are: {', '.join((KERNELS, *files))}")
    for name in chosen:
        if name == KERNELS:
            check_kernels(again)
        elif not files[name]:
            print(f"NOT CHECKED: {name}, as its file is in none of your folders (pixi run models FOLDER...)")
        else:
            made = definition_of(files[name])(files[name])
            whole = made.whole()
            compare(name, CASES / name / "graph.txt", graph_of(made, whole), again)
            if weights:
                compare(f"{name}, weights", CASES / name / "weights.txt", weights_of(made, whole), again)
    print(
        "OK"
        if not failed
        else f"FAILED: {', '.join(failed)}\nIf a change is right: pixi run test-unchanged again"
    )
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
