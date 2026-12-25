"""Times this project's OLMoE on the recorded prompts: greedy, 200 new tokens each. Prints one JSON line. Usage: ours.py MODEL PROMPTS BITS"""

import json
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
from engine.models.olmoe import Olmoe

bits, _, rest = sys.argv[3].partition("/")  # as in tests/olmoe.py
e = Olmoe(sys.argv[1], bits=int(bits), rest=int(rest or bits), log=lambda *a: print(*a, file=sys.stderr))
e.reuses = False  # as llama.cpp here
out = []
for name, ids in json.loads(Path(sys.argv[2]).read_text()).items():
    r = e.write(ids, 200)
    out.append({"name": name, "prompt_ms": r.read_ms, "ms": r.write_ms, "hit": r.hit_rate})
print("RESULT " + json.dumps(out))
