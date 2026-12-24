"""Record which experts OLMoE picks, per layer and token. Usage: make_traces.py MODEL OUT [new_tokens] [threads] [ids...]"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.streamers import BaseStreamer

model_dir, out = sys.argv[1], Path(sys.argv[2])
new = int(sys.argv[3]) if len(sys.argv) > 3 else 200
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 6)
only = set(sys.argv[5:])
out.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained(model_dir)
t = time.time()
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).eval()
print(f"loaded in {time.time() - t:.0f}s", flush=True)

calls = {}
for i, layer in enumerate(model.model.layers):
    layer.mlp.gate.register_forward_hook(
        lambda m, a, o, i=i: calls.setdefault(i, []).append(o[2].cpu().numpy().astype(np.uint8))
    )


class Progress(BaseStreamer):
    """Prints the decode speed every 20 tokens."""

    def __init__(self):
        self.n, self.t = -1, 0.0  # the first put() is the prompt

    def put(self, value):
        self.n += 1
        if self.n == 1:
            self.t = time.time()
        elif self.n > 1 and self.n % 20 == 0:
            print(f"  {self.n} tokens, {(time.time() - self.t) / (self.n - 1):.2f} s/token", flush=True)

    def end(self):
        pass


for p in json.loads((Path(__file__).parent / "prompts.json").read_text()):
    if only and p["id"] not in only:
        continue
    if (out / f"{p['id']}.npz").exists():  # resume: keep finished prompts
        print(f"{p['id']}: already recorded", flush=True)
        continue
    torch.manual_seed(0)  # per prompt, so a resumed run gives the same text
    calls.clear()
    enc = tok.apply_chat_template(
        [{"role": "user", "content": p["text"]}],
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    n = enc["input_ids"].shape[1]
    t = time.time()
    with torch.inference_mode():
        g = model.generate(
            **enc, max_new_tokens=new, do_sample=True, temperature=0.7, top_p=0.9, streamer=Progress()
        )
    ids = np.stack([np.concatenate(calls[i]) for i in range(len(calls))], 1)  # token, layer, k
    assert ids.shape[0] == g.shape[1] - 1, (ids.shape, g.shape)
    text = tok.decode(g[0, n:], skip_special_tokens=True)
    (out / f"{p['id']}.txt").write_text(text)
    np.savez_compressed(out / f"{p['id']}.npz", experts=ids, prompt_tokens=n)
    print(f"{p['id']}: prompt {n}, new {g.shape[1] - n}, {time.time() - t:.0f}s | {text[:90]!r}", flush=True)
