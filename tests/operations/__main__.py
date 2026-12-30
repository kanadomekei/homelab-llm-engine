"""Whether our GPU operations give the right numbers in a MAX graph: each against a plain calculation with NumPy.

Usage: pixi run test-operations [NAME...]        attention distance mixing choose delta experts dense

The products alone are checked by tests/engine/test_kernels.mojo. The plain calculations are written from what the operations promise,
not from how they work, and in float64. They see a conversation as the engine reads it: in pieces, the last ones of one token or a few.
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from tests.operations import common
from tests.operations.attention import check_attention, check_distance
from tests.operations.delta import check_delta
from tests.operations.experts import check_dense, check_experts
from tests.operations.mixing import check_choose, check_mixing

failed = 0
CHECKS = {
    "attention": check_attention,
    "distance": check_distance,
    "mixing": check_mixing,
    "choose": check_choose,
    "delta": check_delta,
    "experts": check_experts,
    "dense": check_dense,
}
if len(sys.argv) == 2:
    CHECKS[sys.argv[1]]()
else:  # each in a process of its own, a few at once: compiling the graphs takes the most time
    names = sys.argv[1:] or [*CHECKS]
    with ThreadPoolExecutor(3) as some:
        run = partial(subprocess.run, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for name, done in zip(
            names, some.map(lambda name: run([sys.executable, "-m", "tests.operations", name]), names)
        ):
            print(f"== {name}\n{done.stdout}", end="", flush=True)
            failed += done.returncode != 0
    print("FAIL" if failed else "OK")
sys.exit(bool(failed or common.failed))
