"""Text to tokens and back for Gemma, from what its GGUF file holds. No other files are needed."""

import jinja2
from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers

CONTROL = 3  # GGUF's type of the tokens that are not text


def _refuse(message):
    raise ValueError(message)


class GemmaTokenizer:
    def __init__(self, meta):
        m = lambda k: meta["tokenizer." + k]
        words = m("ggml.tokens")
        merges = [tuple(p.split(" ", 1)) for p in m("ggml.merges")]
        numbers = {w: i for i, w in enumerate(words)}
        self.tok = Tokenizer(
            models.BPE(numbers, merges, unk_token="<unk>", fuse_unk=True, byte_fallback=True)
        )
        self.tok.normalizer = normalizers.Replace(" ", "▁")
        self.tok.decoder = decoders.Sequence(
            [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
        )
        control = [w for w, kind in zip(words, m("ggml.token_type")) if kind == CONTROL]
        self.tok.add_special_tokens([AddedToken(w, special=True, normalized=False) for w in control])

        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.globals["raise_exception"] = _refuse
        self.template = env.from_string(m("chat_template"))
        self.bos = words[m("ggml.bos_token_id")]
        self.ends = {m("ggml.eos_token_id"), m("ggml.eot_token_id")}

    def chat(self, text, think=False):
        """The tokens of one user message, ready for the answer."""
        messages = [{"role": "user", "content": text}]
        return self.encode(
            self.template.render(
                messages=messages, add_generation_prompt=True, bos_token=self.bos, enable_thinking=think
            )
        )

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)
