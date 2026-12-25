"""Writes what the Python engine answers to 400 random tokens, for test_numbers.mojo to compare. Usage: numbers_cases.py MODEL.gguf OUT SLOTS"""

import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[2])
import numpy as np

from engine.engine import to_host
from engine.models import model_class

READ = 300
path, out, slots = sys.argv[1], sys.argv[2], int(sys.argv[3])
e = model_class(path)(path, slots=slots, max_len=4096)
ids = [int(i) for i in np.random.default_rng(0).integers(1000, 50000, READ + 100)]
logits = [to_host(e.step(ids[:READ], 0)[0])[-1].copy()]
logits += [to_host(e.step([token], i)[0])[-1].copy() for i, token in enumerate(ids) if i >= READ]
np.array(ids, np.uint32).tofile(out + ".ids")
np.stack(logits).astype(np.float32).tofile(out + ".logits")
