"""Runs benchmarks/servers.py on llama.cpp, with its expert cache and as much VRAM as you give it.

Usage: python3 benchmarks/servers_llama.py FILE.gguf CACHE_MIB [ROUNDS] [OUT.json] [more options for llama-server]

It says how much VRAM llama.cpp takes in all: choose CACHE_MIB so that this is what the other engine takes. LLAMA_CONTAINER: the command
to use instead of docker.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[0] = str(ROOT)
from support.llama_server import LlamaServer, limits, room_for, vram_used

gguf, room, rounds, out, *more = [*sys.argv[1:], *["3", "/dev/null"][len(sys.argv) - 3 :]]
args = (
    f"-ngl all -cmoe --moe-cache-mib {room} -fit off -c 32768 -np 1 -b 2048 -ub 2048 -t 8 --no-webui --jinja"
)
before = vram_used()
with LlamaServer(gguf, [*args.split(), *more], limits(8, room_for(Path(gguf)))) as server:
    print(f"ready in {server.ready_in:.0f} s", flush=True)
    url = f"http://127.0.0.1:{server.port}/v1"
    subprocess.run(
        [sys.executable, str(ROOT / "benchmarks/servers.py"), url, "none", rounds, out], check=True
    )
    print(f"its own VRAM: {vram_used() - before:,} MiB")
