"""Times this project's engine on the recorded prompts: greedy, 200 new tokens each. Prints one JSON line. Usage: ours.py MODEL PROMPTS BITS"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stage3"))
from engine import *  # noqa: E402,F403

bits, _, rest = sys.argv[3].partition("/")            # as in stage3/verify.py
e = Engine(sys.argv[1], bits=int(bits), rest=int(rest or bits), log=lambda *a: print(*a, file=sys.stderr)); out = []
for name, ids in json.loads(Path(sys.argv[2]).read_text()).items():
    t = time.perf_counter(); token = e.prefill(ids)[0].to(CPU()).to_numpy().item(); first = time.perf_counter() - t
    a, t = e.counters(), time.perf_counter()
    for i in range(199): token = e.step([token], len(ids) + i)[1].to(CPU()).to_numpy().item()
    ms = (time.perf_counter() - t) * 1e3 / 199; b = e.counters()
    out.append({"name": name, "prompt_ms": first * 1e3 / len(ids), "ms": ms, "hit": float(1 - (b[1] - a[1]) / (b[0] - a[0]))})
print("RESULT " + json.dumps(out))
