"""Compares our engine with llama.cpp: the same prompts and file, expert caches of the same size, in turn.

Usage: against_llama.py GGUF [rounds] [new_tokens] [prompts]    (outside the container; LLAMA_CONTAINER as in support/llama_server.py)
prompts: data/gemma4/reference.json (or gpt_oss, by the file), or reference_long.json for reading speed
llama.cpp runs in two ways: with its expert cache, and with as many whole layers in VRAM as fit the same room, the others' experts on the CPU.
"""

import json
import os
import re
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(ROOT)
from engine.gguf import GGUF
from support.llama_server import LlamaServer, in_turn, limits, result_of

KIND = GGUF(sys.argv[1]).meta["general.architecture"].replace("-", "_")
REF = sys.argv[4] if len(sys.argv) > 4 else f"data/{KIND}/reference.json"
rows = json.loads((ROOT / REF).read_text())
LONG = max(len(r["prompt"]) for r in rows) > 1000
LEN = 3200 if LONG else 2048
# Layers, experts of each, an expert's bytes in the file, and our slots for short and long texts
SIZES = {"gemma4": (30, 128, 3345408, 76, 72), "gpt_oss": (24, 32, 13219200, 24, 23)}
LAYERS, EXPERTS, BYTES, *SLOTS = SIZES[KIND]
SLOTS = SLOTS[LONG]
ROOM = {  # the same number of experts in VRAM as in our slots
    "cache": f"-cmoe --moe-cache-mib {SLOTS * LAYERS * BYTES // 2**20 + 1}",
    "layers": f"-ncmoe {LAYERS - SLOTS * LAYERS // EXPERTS}",
}


def ours_inside(gguf, new):
    """Runs inside the MAX container."""
    from engine.models import model_class

    e = model_class(gguf)(gguf, SLOTS, LEN, log=lambda *a: None)
    e.reuses = False  # as llama.cpp here
    out = []
    for r in rows:
        w = e.write(r["prompt"], new)
        out.append({"id": r["id"], "prompt_ms": w.read_ms, "ms": w.write_ms, "hit": w.hit_rate})
    print("RESULT " + json.dumps(out))


def ours(gguf, new):
    script = [
        ROOT / "run.sh",
        "benchmarks/against_llama.py",
        f"/models/{gguf.name}",
        "1",
        str(new),
        REF,
        "inside",
    ]
    out = result_of(script, env=os.environ | {"MODELS": str(gguf.parent)})
    return out, f"{mean(x['hit'] for x in out):.1%}"


def llama(gguf, new, room):
    batch = 2048 if LONG else 512
    args = f"-ngl all {ROOM[room]} -lm none -c {LEN} -np 1 -b {batch} -ub {batch}"
    args += " -t 8 -fit off --no-webui -lv 4"
    out = []
    with LlamaServer(gguf, args.split(), limits(8, "20g")) as server:
        for r in rows:
            t = server.complete(r["prompt"], new)["timings"]
            out.append(
                {"id": r["id"], "prompt_ms": t["prompt_per_token_ms"], "ms": t["predicted_per_token_ms"]}
            )
        rate = re.findall(r"hit rate\D*([\d.]+)", server.stop())
    return out, f"{rate[-1]}%" if rate else "unknown"


def main():
    gguf = Path(sys.argv[1]).resolve()
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    new = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    for n, name in in_turn(["ours", *ROOM], rounds):
        out, hit = ours(gguf, new) if name == "ours" else llama(gguf, new, name)
        write, read = [x["ms"] for x in out], [x["prompt_ms"] for x in out]
        print(
            f"round {n + 1} {name:6s} {mean(write):5.1f} ms a token ({' '.join(f'{x:.1f}' for x in write)}), "
            f"prompt {mean(read):.2f} ms a token ({' '.join(f'{x:.2f}' for x in read)}), hit rate {hit}",
            flush=True,
        )


if sys.argv[-1] == "inside":
    ours_inside(sys.argv[1], int(sys.argv[3]))
else:
    main()
