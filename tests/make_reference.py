"""Runs the original transformers OLMoE layers one at a time, in float32 and bfloat16, and saves the results.

The float32 run is the reference; the bfloat16 run shows how much error 16-bit rounding alone causes.
Usage: make_reference.py MODEL TRACES OUT
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.masking_utils import create_causal_mask
from transformers.models.olmoe.modeling_olmoe import OlmoeDecoderLayer, OlmoeRMSNorm, OlmoeRotaryEmbedding

model, traces, out = map(Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(6)
torch.set_grad_enabled(False)
cfg = AutoConfig.from_pretrained(model)
cfg._attn_implementation = "eager"
tok = AutoTokenizer.from_pretrained(model)
index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
files = {f: safe_open(model / f, "pt") for f in set(index.values())}
get = lambda name: files[index[name]].get_tensor(name)

seqs, prompts = [], []
for p in json.loads((Path(__file__).parent / "prompts.json").read_text()):
    ids = tok.apply_chat_template(
        [{"role": "user", "content": p["text"]}], add_generation_prompt=True, return_dict=True
    )["input_ids"]
    prompts.append((p["id"], len(ids)))
    seqs.append(ids + tok((traces / f"{p['id']}.txt").read_text(), add_special_tokens=False)["input_ids"])


def layer_weights(i):
    pre = f"model.layers.{i}."
    w = {}
    for name in index:
        if name.startswith(pre) and ".experts." not in name:
            w[name[len(pre) :]] = get(name)
    e = lambda part: [get(f"{pre}mlp.experts.{j}.{part}_proj.weight") for j in range(cfg.num_experts)]
    w["mlp.experts.gate_up_proj"] = torch.stack([torch.cat(p) for p in zip(e("gate"), e("up"))])
    w["mlp.experts.down_proj"] = torch.stack(e("down"))
    return w


embed, head, norm_w = get("model.embed_tokens.weight"), get("lm_head.weight"), get("model.norm.weight")
rope = OlmoeRotaryEmbedding(cfg)
types = {"f32": torch.float32, "bf16": torch.bfloat16}
h = {k: [embed.to(d)[torch.tensor(s)][None] for s in seqs] for k, d in types.items()}
save = {"ids": np.concatenate(seqs), "lengths": np.array([len(s) for s in seqs])}
flat = lambda xs: torch.cat([x[0] for x in xs]).float().numpy()
save["f32_h0"] = flat(h["f32"])
experts = {k: [] for k in types}
t = time.time()
for i in range(cfg.num_hidden_layers):
    w = layer_weights(i)
    for k, d in types.items():
        with torch.device("meta"):
            layer = OlmoeDecoderLayer(cfg, i)
        layer.load_state_dict({n: v.to(d) for n, v in w.items()}, strict=True, assign=True)
        got = []
        layer.mlp.gate.register_forward_hook(lambda m, a, o: got.append(o[2].numpy()))
        for n, x in enumerate(h[k]):
            pos = torch.arange(x.shape[1])[None]
            mask = create_causal_mask(
                config=cfg, inputs_embeds=x, attention_mask=None, cache=None, position_ids=pos
            )
            h[k][n] = layer(x, attention_mask=mask, position_ids=pos, position_embeddings=rope(x, pos))
        experts[k].append(np.concatenate(got))
        save[f"{k}_h{i + 1}"] = flat(h[k])
    print(f"layer {i}: {time.time() - t:.0f}s", flush=True)
for k, d in types.items():
    norm = OlmoeRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
    norm.weight = torch.nn.Parameter(norm_w.to(d))
    save[f"{k}_logits"] = (
        torch.cat([torch.nn.functional.linear(norm(x), head.to(d))[0] for x in h[k]]).float().numpy()
    )
    save[f"{k}_experts"] = np.stack(experts[k], 1).astype(np.int32)
for k, v in save.items():
    np.save(out / f"{k}.npy", v)

# Cross-check with make_traces.py, which loaded the model the normal way (from_pretrained).
at = 0
same = []
for (name, n), s in zip(prompts, seqs):
    rec = np.load(traces / f"{name}.npz")["experts"][:n]
    mine = save["bf16_experts"][at : at + n]
    at += len(s)
    same.append(np.mean([len(set(a) & set(b)) / 8 for a, b in zip(rec.reshape(-1, 8), mine.reshape(-1, 8))]))
rel = np.linalg.norm(save["bf16_logits"] - save["f32_logits"]) / np.linalg.norm(save["f32_logits"])
print(f"{len(save['ids'])} tokens; prompt experts shared with make_traces.py: {np.mean(same):.2%}")
print(
    f"bf16 vs f32: logit error {rel:.2%}, same top token {(save['bf16_logits'].argmax(1) == save['f32_logits'].argmax(1)).mean():.2%}"
)
