"""Runs the whole model with the expert cache over the recorded texts and compares with the original model.

Prompts go in small chunks, the rest one token at a time, as in a chat. Usage: verify.py MODEL REF TRACES [slots]
"""
import json
from engine import *
from cache import OWNER

model, refs, traces = map(Path, sys.argv[1:4]); slots = int(sys.argv[4]) if len(sys.argv) > 4 else 37
say = lambda *a: print(*a, flush=True)
e = Engine(model, slots, log=say); ref = lambda n: np.load(refs / f"{n}.npy", mmap_mode="r")
names = [p["id"] for p in json.loads((ROOT / "stage0/prompts.json").read_text())]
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
say(f"{len(ms)} single-token steps, {slots} slots: hit rate {1 - miss / need:.1%}, mean {np.mean(ms):.1f} ms, median {np.median(ms):.1f}, p95 {np.percentile(ms, 95):.1f}")
state, held, wrong, per = e.state.to(CPU()).to_numpy(), 0, 0, 5 + len(layer_shapes(e.c))
for l in range(e.c.layers):                                    # what the copies left in VRAM, against the originals in RAM
    _, *pools = e.inputs[4 + l * per:7 + l * per]; hosts = e.inputs[7 + l * per:9 + l * per]
    for pool, host in zip(pools, hosts):
        pool, host = pool.view(DType.uint16).to(CPU()).to_numpy(), host.view(DType.uint16).to_numpy()
        for slot, owner in enumerate(state[l, OWNER:OWNER + slots]):
            if owner: held += 1; wrong += not np.array_equal(pool[slot], host[owner - 1])
say(f"cache contents: {held} matrices checked, {wrong} differ from RAM"); ok = ok and held and not wrong
sys.exit(not ok)
