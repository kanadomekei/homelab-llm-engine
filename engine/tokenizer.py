"""Text to tokens and back for Gemma, from what its GGUF file holds. No other files are needed."""
import jinja2
from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers


class GemmaTokenizer:
    def __init__(self, meta):
        m = lambda k: meta["tokenizer." + k]; words = m("ggml.tokens")
        self.tok = t = Tokenizer(models.BPE({w: i for i, w in enumerate(words)}, [tuple(p.split(" ", 1)) for p in m("ggml.merges")], unk_token="<unk>", fuse_unk=True, byte_fallback=True))
        t.normalizer = normalizers.Replace(" ", "▁"); t.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()])
        t.add_special_tokens([AddedToken(w, special=True, normalized=False) for w, k in zip(words, m("ggml.token_type")) if k == 3])     # 3: control tokens
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]); env.globals["raise_exception"] = lambda s: (_ for _ in ()).throw(ValueError(s))
        self.template = env.from_string(m("chat_template")); self.bos = words[m("ggml.bos_token_id")]; self.ends = {m("ggml.eos_token_id"), m("ggml.eot_token_id")}

    def chat(self, text, think=False): return self.encode(self.template.render(messages=[{"role": "user", "content": text}], add_generation_prompt=True, bos_token=self.bos, enable_thinking=think))
    def encode(self, text): return self.tok.encode(text, add_special_tokens=False).ids
    def decode(self, ids): return self.tok.decode(ids, skip_special_tokens=True)
