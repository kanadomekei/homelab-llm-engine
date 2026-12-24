"""Generates text with the expert cache and shows where the time goes. Usage: generate.py MODEL BITS PROMPT...

MODEL is OLMoE's folder with BITS 8 or 16, or Gemma 4's GGUF file with BITS 4. Always takes the likeliest token.
"""
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
from engine.engine import *

say = lambda *a: print(*a, flush=True); model, bits = sys.argv[1], int(sys.argv[2])
if model.endswith(".gguf"):
    from engine.models.gemma4 import Gemma4
    from engine.tokenizer import GemmaTokenizer
    assert bits == 4, "this file has 4-bit weights"; e = Gemma4(model, log=say); tok = GemmaTokenizer(e.file.meta); encode, decode, ends = tok.chat, tok.decode, tok.ends
else:
    from transformers import AutoTokenizer
    e = Engine(model, log=say, bits=bits); tok = AutoTokenizer.from_pretrained(model); ends = {tok.eos_token_id}
    decode = lambda ids: tok.decode(ids, skip_special_tokens=True)
    encode = lambda text: tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, return_dict=True)["input_ids"]

def generate(prompt, new=300):
    ids = encode(prompt)
    t = time.perf_counter(); token = e.prefill(ids)[0].to(CPU()).to_numpy().item(); first = time.perf_counter() - t
    a, t, out = e.counters(), time.perf_counter(), [token]
    while len(out) < new and out[-1] not in ends and len(ids) + len(out) < e.max_len:
        out.append(e.step(out[-1:], len(ids) + len(out) - 1)[1].to(CPU()).to_numpy().item())
    ms = (time.perf_counter() - t) * 1e3 / max(len(out) - 1, 1); b = e.counters()
    return out, first, len(ids), ms, 1 - (b[1] - a[1]) / (b[0] - a[0])

def all_hits():
    ts = []
    for _ in range(150):                                      # the same token again and again: nothing to copy
        t = time.perf_counter(); e.step([100], 0)[1].to(CPU()).to_numpy(); ts.append((time.perf_counter() - t) * 1e3)
    return np.median(ts[50:])

say(f"computing alone (all hits): {all_hits():.1f} ms per token")
for p in sys.argv[3:]:
    out, first, n, ms, hit = generate(p)
    say(f"--- {n} prompt tokens in {first:.2f} s, then {len(out)} tokens at {ms:.1f} ms ({1e3 / ms:.0f} per second), hit rate {hit:.1%}")
    say(decode(out))
