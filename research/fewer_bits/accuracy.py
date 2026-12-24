"""How much does storing the experts in fewer bits change the answers? Runs on the CPU, layer by layer, in float32.

Only the experts are rounded; everything else stays exact. Compared with tests/make_reference.py's float32 results.
  q8 row    8 bits, one scale for each row of 1024 or 2048 weights
  q8 32     8 bits, one 16-bit scale for every 32 weights (8.5 bits each)
  q4 32     4 bits, one 16-bit scale for every 32 weights (4.5 bits each)
Usage: accuracy.py MODEL REF [layers]
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig
from transformers.masking_utils import create_causal_mask
from transformers.models.olmoe.modeling_olmoe import OlmoeDecoderLayer, OlmoeRMSNorm, OlmoeRotaryEmbedding

model, refs = map(Path, sys.argv[1:3])
torch.set_num_threads(4)
torch.set_grad_enabled(False)
cfg = AutoConfig.from_pretrained(model)
cfg._attn_implementation = "eager"
layers = int(sys.argv[3]) if len(sys.argv) > 3 else cfg.num_hidden_layers
index = {}
for f in model.glob("*.safetensors"):
    fd = os.open(f, os.O_RDONLY)
    n = int.from_bytes(os.pread(fd, 8, 0), "little")
    for k, v in json.loads(os.pread(fd, n, 8)).items():
        if k != "__metadata__":
            assert v["dtype"] == "BF16"
            index[k] = (
                fd,
                8 + n + v["data_offsets"][0],
                v["data_offsets"][1] - v["data_offsets"][0],
                v["shape"],
            )


def get(name):
    """Plain reads that leave nothing in the page cache: a mapped 14 GB file under a memory limit is read again and again."""
    fd, at, size, shape = index[name]
    b = bytearray(size)
    got = 0
    while got < size:
        got += os.preadv(fd, [memoryview(b)[got:]], at + got)
    os.posix_fadvise(fd, at, size, os.POSIX_FADV_DONTNEED)
    return torch.frombuffer(b, dtype=torch.bfloat16).reshape(shape)


ref = lambda n: np.load(refs / f"{n}.npy", mmap_mode="r")
ends = np.cumsum(ref("lengths"))
spans = list(zip(ends - ref("lengths"), ends))
ids = torch.tensor(np.array(ref("ids")))


def rounded(w, bits, block):
    """Symmetric rounding of the last dimension. For 4 bits the best of a few scales is kept for each block."""
    shape = w.shape
    w = w.reshape(-1, block or shape[-1])
    top = 2 ** (bits - 1) - 1
    peak = w.abs().amax(1, keepdim=True).clamp_min(1e-12)
    best, err = None, None
    for shrink in (1.0,) if bits == 8 else (1.0, 0.92, 0.85, 0.78):
        scale = (peak * shrink / top).half().float().clamp_min(1e-7) if block else peak * shrink / top
        r = (w / scale).round_().clamp_(-top - 1, top).mul_(scale)
        e = (r - w).square_().sum(1, keepdim=True)
        if best is None:
            best, err = r, e
        else:
            better = e < err
            best = torch.where(better, r, best)
            err = torch.where(better, e, err)
    return best.reshape(shape)


ways = {"q8 row": (8, 0), "q8 32": (8, 32), "q4 32": (4, 32)}
embed = get("model.embed_tokens.weight").float()
rope = OlmoeRotaryEmbedding(cfg)
h = {k: [embed[ids[a:b]][None] for a, b in spans] for k in ways}
t = time.time()
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
flat = lambda xs: torch.cat([x[0] for x in xs]).numpy()
for i in range(layers):
    pre = f"model.layers.{i}."
    small = {n[len(pre) :]: get(n).float() for n in index if n.startswith(pre) and ".experts." not in n}
    raw = {
        n: get(n)
        for n in sorted((n for n in index if n.startswith(pre + "mlp.experts.")), key=lambda n: index[n][:2])
    }
    loss = []  # in file order
    load = lambda j, *parts: torch.cat([raw[f"{pre}mlp.experts.{j}.{p}_proj.weight"] for p in parts]).float()
    for k, (bits, block) in ways.items():  # one expert at a time, to stay small
        w = dict(small)
        for name, parts in (("gate_up", ("gate", "up")), ("down", ("down",))):
            w[f"mlp.experts.{name}_proj"] = torch.stack(
                [rounded(load(j, *parts), bits, block) for j in range(cfg.num_experts)]
            )
        with torch.device("meta"):
            layer = OlmoeDecoderLayer(cfg, i)
        layer.load_state_dict(w, strict=True, assign=True)
        for n, x in enumerate(h[k]):
            pos = torch.arange(x.shape[1])[None]
            h[k][n] = layer(
                x,
                attention_mask=create_causal_mask(
                    config=cfg, inputs_embeds=x, attention_mask=None, cache=None, position_ids=pos
                ),
                position_ids=pos,
                position_embeddings=rope(x, pos),
            )
        del w, layer
        loss.append(rel(flat(h[k]), ref(f"f32_h{i + 1}")))
    print(
        f"layer {i:2d}: "
        + "  ".join(f"{k} {e:.2%}" for k, e in zip(ways, loss))
        + f"   {time.time() - t:.0f}s",
        flush=True,
    )
if layers < cfg.num_hidden_layers:
    sys.exit()
norm = OlmoeRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
norm.weight = torch.nn.Parameter(get("model.norm.weight").float())
head = get("lm_head.weight").float()
want = torch.tensor(np.array(ref("f32_logits")))
top = want.argmax(1)
true = torch.cat([ids[a + 1 : b] for a, b in spans])
keep = torch.cat([torch.arange(a, b - 1) for a, b in spans])


def report(name, got):
    logp = torch.log_softmax(got[keep], 1)
    base = torch.log_softmax(want[keep], 1)
    print(
        f"{name:22s} logit error {rel(got.numpy(), want.numpy()):6.2%}, same top token {(got.argmax(1) == top).float().mean():.2%}, loss on the texts {-logp.gather(1, true[:, None]).mean():.4f}, "
        f"distance between predictions (KL) {(base.exp() * (base - logp)).sum(1).mean():.5f}"
    )


report("float32 (reference)", want)
report("bf16 (today)", torch.tensor(np.array(ref("bf16_logits"))))
for k in ways:
    report(k, torch.cat([torch.nn.functional.linear(norm(x), head)[0] for x in h[k]]))
