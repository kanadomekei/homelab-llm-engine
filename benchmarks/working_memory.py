"""How much VRAM a model needs besides its weights and memories, for each token that is read at once: `Borrowed.working`.

Usage: MODELS=folder ./run.sh benchmarks/working_memory.py /models/FILE.gguf LAYERS MiB [TOKENS...]

MiB is the most MAX may take. MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_LOG=1 shows every block it asks for, which is how two layers' buffers
in one block were found.
"""

import os
import subprocess
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
MANAGER = "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_"
path, layers, limit = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
lengths = [int(n) for n in sys.argv[4:]] or [512, 1024, 2048]
# before MAX starts
os.environ.update({MANAGER + "SIZE": str(limit << 20), MANAGER + "VMM_PAGE_MB": "2"})

from engine.engine import to_host  # noqa: E402
from engine.models import model_class  # noqa: E402


def used():
    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.check_output(query))


engine = model_class(path)(path, slots=8, max_len=8192, chunk=max(lengths), layers=layers)
loaded = used()
print(f"loaded: {loaded:,} MiB on the whole GPU")
for n in lengths:
    to_host(engine.step([1000] * n, 0)[1])
    more = used() - loaded
    print(f"{n:5} tokens at once: {more:,} MiB more, {more * 1024 / n:.0f} KiB a token", flush=True)
