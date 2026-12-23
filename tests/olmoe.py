"""Runs the whole model with the expert cache over the recorded texts and compares with the original model.

Prompts go in small chunks, the rest one token at a time, as in a chat. Usage: olmoe.py MODEL REF TRACES [bits] [slots]
bits: 8, 16, or 8/16 for 8-bit experts with everything else in 16 bits
"""
import json
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
from engine.engine import *

model, refs, traces = map(Path, sys.argv[1:4]); bits, _, rest = (sys.argv[4] if len(sys.argv) > 4 else "8").partition("/"); bits = int(bits); slots = int(sys.argv[5]) if len(sys.argv) > 5 else None
say = lambda *a: print(*a, flush=True)
e = Engine(model, slots, log=say, bits=bits, rest=int(rest or bits)); slots = e.slots; ref = lambda n: np.load(refs / f"{n}.npy", mmap_mode="r")
names = [p["id"] for p in json.loads((ROOT / "tests/prompts.json").read_text())]
ids, at, rows, ms, need, miss = ref("ids"), 0, [], [], 0, 0
for name, n in zip(names, ref("lengths")):
    s, p = ids[at:at + n], int(np.load(traces / f"{name}.npz")["prompt_tokens"]); at += n
    rows.append(e.prefill(s[:p])[1]); a = e.counters()
    for i in range(p, n):
        t = time.perf_counter(); logits, token = e.step(s[i:i + 1], i); token.to(CPU()).to_numpy(); ms.append((time.perf_counter() - t) * 1e3)
        rows.append(logits.to(CPU()).to_numpy())
    b = e.counters(); need += b[0] - a[0]; miss += b[1] - a[1]
got = np.concatenate(rows); assert e.counters()[2] == 0, "a call overflowed the cache"
want, hf = ref("f32_logits"), ref("bf16_logits"); top = want.argmax(1)
err = lambda x: np.linalg.norm(x - want) / np.linalg.norm(want); acc = lambda x: (x.argmax(1) == top).mean()
say(f"transformers-bf16: error {err(hf):.2%}, same top token {acc(hf):.2%}")
ok = err(got) < 1.25 * err(hf) and acc(got) > acc(hf) - 0.01
say(f"MAX + cache:       error {err(got):.2%}, same top token {acc(got):.2%}  {'OK' if ok else 'FAIL'}")
two = -np.partition(-want, 1, axis=1)[:, :2]; gap = two[:, 0] - two[:, 1]; size = np.sqrt(np.mean((got - want) ** 2))     # is the order only swapped where it was close?
for who, x in (("transformers-bf16", hf), ("MAX + cache", got)): d = x.argmax(1) != top; say(f"{who}: {d.sum()} other top tokens; the original's lead there: median {np.median(gap[d]):.2f}, largest {gap[d].max():.2f} (everywhere: median {np.median(gap):.2f})")
say(f"typical error of one logit: {size:.2f}")
say(f"{len(ms)} single-token steps, {bits} bits, {slots} slots: hit rate {1 - miss / need:.1%}, mean {np.mean(ms):.1f} ms, median {np.median(ms):.1f}, p95 {np.percentile(ms, 95):.1f}")
state, held, wrong = e.state.to(CPU()).to_numpy(), 0, 0
for l in range(e.c.layers):                                    # what the copies left in VRAM, against the originals in RAM
    for pool, host in zip(*e.pools[l]):
        pool, host = (b.view(DType.int8 if bits == 8 else DType.uint16).to(CPU()).to_numpy() for b in (pool, host))
        for slot, owner in enumerate(state[l, OWNER:OWNER + slots]):
            if owner: held += 1; wrong += not np.array_equal(pool[slot], host[owner - 1])
say(f"cache contents: {held} matrices checked, {wrong} differ from RAM"); ok = ok and held and not wrong
sys.exit(not ok)
