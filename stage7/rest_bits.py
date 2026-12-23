"""What do 8 bits for the attention and the last product save? Runs both forms of the whole engine in one process, in turn.

The experts are shared, so both fit in VRAM (about 8.5 GB), and a busy PC slows both alike. Usage: rest_bits.py MODEL REF [pairs]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stage3"))
from engine import *  # noqa: E402,F403

say = lambda *a: print(*a, flush=True); e = Engine(sys.argv[1], log=say); c, n = e.c, len(rest_types(e.c, 8)); per = 7 + n; first = len(e.inputs) - per * c.layers
other = [Buffer.from_numpy(e.state.to(CPU()).to_numpy()).to(e.dev), *e.inputs[1:3], *e.product(["lm_head.weight"], 16)]
for l in range(c.layers): other += [e.new_kv(e.max_len), *e.inputs[first + l * per + 1:first + l * per + 7], *e.others(l, 16)]
forms = {"all 8 bits": (e.model, e.inputs), "experts only": (e.load(model_graph(c, e.slots, e.max_len, 8, 16)), other)}; say("built")
ids = np.load(Path(sys.argv[2]) / "ids.npy")[:400]; ms = {k: [] for k in forms}
for r in range(int(sys.argv[3]) if len(sys.argv) > 3 else 100):
    for k in (list(forms) if r % 2 else list(forms)[::-1]):
        model, inputs = forms[k]; a = []
        for i in range(40):                                    # the same positions and words for both
            at = (r * 40 + i) % 400; t = time.perf_counter()
            model.execute(Buffer.from_numpy(ids[at:at + 1].astype(np.int64)).to(e.dev), Buffer.from_numpy(np.array(at, np.int64)), *inputs)[1].to(CPU()).to_numpy(); a.append(time.perf_counter() - t)
        ms[k].append(np.mean(a[2:]) * 1e3)
a, b = (np.array(ms[k]) for k in forms); rng = np.random.default_rng(0); boot = [np.median(rng.choice(b - a, len(a))) for _ in range(2000)]
for k, v in ms.items(): say(f"{k:13s} median {np.median(v):.2f} ms a token, quietest tenth {np.percentile(v, 10):.2f}")
say(f"saved {np.median(b - a):.2f} ms (95%: {np.percentile(boot, 2.5):.2f} to {np.percentile(boot, 97.5):.2f}), {np.median(a / b):.2f} of the time")
