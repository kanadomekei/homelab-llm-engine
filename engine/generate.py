"""Generates text with the expert cache and shows where the time goes. Usage: generate.py MODEL BITS PROMPT...

MODEL is OLMoE's folder with BITS 8 or 16, or the GGUF file of Gemma 4 or gpt-oss with BITS 4. Always takes the likeliest token.
"""

import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import numpy as np

from engine.engine import to_host


def say(*a):
    print(*a, flush=True)


def open_gguf(path, bits):
    """The engine, a prompt's text to tokens, tokens to text, and the tokens that end an answer."""
    from engine.models import model_class
    from engine.tokenizer import tokenizer

    assert bits == 4, "this file has 4-bit weights"
    e = model_class(path)(path, log=say)
    tok = tokenizer(e.file.meta)
    return e, tok.chat, tok.decode, tok.ends


def open_olmoe(folder, bits):
    from transformers import AutoTokenizer

    from engine.models.olmoe import Olmoe

    e = Olmoe(folder, log=say, bits=bits)
    tok = AutoTokenizer.from_pretrained(folder)

    def encode(text):
        messages = [{"role": "user", "content": text}]
        return tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True)["input_ids"]

    return e, encode, lambda ids: tok.decode(ids, skip_special_tokens=True), {tok.eos_token_id}


def all_hits(e):
    """Milliseconds a token when there is nothing to copy: the same token again and again."""
    ms = []
    for _ in range(150):
        t = time.perf_counter()
        to_host(e.step([100], 0)[1])
        ms.append((time.perf_counter() - t) * 1e3)
    return np.median(ms[50:])


def main(model, bits, prompts):
    e, encode, decode, ends = (open_gguf if model.endswith(".gguf") else open_olmoe)(model, bits)
    say(f"computing alone (all hits): {all_hits(e):.1f} ms per token")
    for text in prompts:
        ids = encode(text)
        r = e.write(ids, 300, ends)
        say(
            f"--- {len(ids)} prompt tokens in {r.read_ms * len(ids) / 1e3:.2f} s, then {len(r.tokens)} tokens "
            f"at {r.write_ms:.1f} ms ({1e3 / r.write_ms:.0f} per second), hit rate {r.hit_rate:.1%}"
        )
        say(decode(r.tokens))


main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
