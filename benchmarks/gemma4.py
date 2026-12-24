"""Compares our Gemma 4 with llama.cpp: the same prompts and file, expert caches of the same size, in turn.

Usage: gemma4.py GGUF [rounds] [new_tokens] [prompts]    (outside the container; LLAMA_CONTAINER as in support/llama_server.py)
prompts: data/gemma4/reference.json, or reference_long.json for reading speed
"""

import json
import os
import re
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(ROOT)
from support.llama_server import LlamaServer, in_turn, limits, result_of

REF = sys.argv[4] if len(sys.argv) > 4 else "data/gemma4/reference.json"
rows = json.loads((ROOT / REF).read_text())
LONG = max(len(r["prompt"]) for r in rows) > 1000
SLOTS, LEN = (72, 3200) if LONG else (76, 2048)
MIB = SLOTS * 30 * 3345408 // 2**20 + 1  # the same room for experts as our slots


def ours_inside(gguf, new):
    """Runs inside the MAX container."""
    from engine.models.gemma4 import Gemma4

    e = Gemma4(gguf, SLOTS, LEN, log=lambda *a: None)
    out = []
    for r in rows:
        w = e.write(r["prompt"], new)
        out.append({"id": r["id"], "prompt_ms": w.read_ms, "ms": w.write_ms, "hit": w.hit_rate})
    print("RESULT " + json.dumps(out))


def ours(gguf, new):
    script = [ROOT / "run.sh", "benchmarks/gemma4.py", f"/models/{gguf.name}", "1", str(new), REF, "inside"]
    out = result_of(script, env=os.environ | {"MODELS": str(gguf.parent)})
    return out, f"{mean(x['hit'] for x in out):.1%}"


def llama(gguf, new):
    batch = 2048 if LONG else 512
    args = f"-ngl all -cmoe --moe-cache-mib {MIB} -lm none -c {LEN} -np 1 -b {batch} -ub {batch}"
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
    for n, name in in_turn(["ours", "llama.cpp"], rounds):
        out, hit = (ours if name == "ours" else llama)(gguf, new)
        write, read = [x["ms"] for x in out], [x["prompt_ms"] for x in out]
        print(
            f"round {n + 1} {name:9s} {mean(write):5.1f} ms a token ({' '.join(f'{x:.1f}' for x in write)}), "
            f"prompt {mean(read):.2f} ms a token ({' '.join(f'{x:.2f}' for x in read)}), hit rate {hit}",
            flush=True,
        )


if sys.argv[-1] == "inside":
    ours_inside(sys.argv[1], int(sys.argv[3]))
else:
    main()
