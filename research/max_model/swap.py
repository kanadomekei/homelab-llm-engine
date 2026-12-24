"""Runs one of the Gemma 4 scripts on the model built from MAX's definition instead of ours.

Usage: MODELS=DIR ./run.sh research/max_model/swap.py tests/gemma4.py /models/FILE.gguf data/gemma4/reference.json [slots] [prompts]
       MODELS=DIR ./run.sh research/max_model/swap.py benchmarks/gemma4.py /models/FILE.gguf 1 200 data/gemma4/reference.json inside
With "max-attention" before the script, the attention and the memory of the conversation are MAX's too.
"""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:1] = [str(ROOT), str(ROOT / "research/max_model")]
if sys.argv[1] == "max-attention":
    os.environ["ATTENTION"] = "max"  # read when gemma4_max is imported
    del sys.argv[1]
from gemma4_max import Gemma4Max

import engine.models.gemma4 as ours

ours.Gemma4 = Gemma4Max
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, "")  # the script replaces the first entry
runpy.run_path(str(ROOT / script), run_name="__main__")
