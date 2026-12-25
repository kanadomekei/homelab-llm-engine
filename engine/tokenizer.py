"""Text to tokens and back, from what a model's GGUF file holds. No other files are needed."""

from datetime import datetime

import jinja2
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

CONTROL = 3  # GGUF's type of the tokens that are not text
# How GPT-4o's tokenizer cuts a text before it looks for tokens (OpenAI's tiktoken, o200k; MIT)
SUFFIX = "(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
UPPER, LOWER = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]", r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
GPT_4O = "|".join(
    [
        rf"[^\r\n\p{{L}}\p{{N}}]?{UPPER}*{LOWER}+{SUFFIX}",
        rf"[^\r\n\p{{L}}\p{{N}}]?{UPPER}+{LOWER}*{SUFFIX}",
        r"\p{N}{1,3}",
        r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
        r"\s*[\r\n]+",
        r"\s+(?!\S)",
        r"\s+",
    ]
)


def _refuse(message):
    raise ValueError(message)


def tokenizer(meta):
    """The one a GGUF file asks for."""
    kind = meta["tokenizer.ggml.model"], meta.get("tokenizer.ggml.pre")
    if kind == ("gpt2", "gpt-4o"):
        return Gpt4oTokenizer(meta)
    assert kind[0] == "gemma4", f"no tokenizer for {kind}"
    return GemmaTokenizer(meta)


class GgufTokenizer:
    def __init__(self, meta):
        m = lambda k: meta["tokenizer." + k]
        words = m("ggml.tokens")
        merges = [tuple(p.split(" ", 1)) for p in m("ggml.merges")]
        self.tok = self.words_to_tokens({w: i for i, w in enumerate(words)}, merges)
        control = [w for w, kind in zip(words, m("ggml.token_type")) if kind == CONTROL]
        self.tok.add_special_tokens([AddedToken(w, special=True, normalized=False) for w in control])

        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.globals["raise_exception"] = _refuse
        env.globals["strftime_now"] = lambda form: datetime.now().strftime(form)
        self.template = env.from_string(m("chat_template"))
        self.bos = words[m("ggml.bos_token_id")]
        self.ends = {m("ggml.eos_token_id"), meta.get("tokenizer.ggml.eot_token_id", m("ggml.eos_token_id"))}

    def chat(self, messages, think=False):
        """The tokens of a conversation [{"role": "user" or "assistant", "content": text}...], ready for the next answer."""
        return self.encode(
            self.template.render(
                messages=messages, add_generation_prompt=True, bos_token=self.bos, enable_thinking=think
            )
        )

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    def answer(self, ids):
        """The text of an answer, without what the model thought before it."""
        return self.decode(ids)

    def thinking(self, ids):
        """What the model thought before its answer."""
        return ""


class GemmaTokenizer(GgufTokenizer):
    def words_to_tokens(self, numbers, merges):
        tok = Tokenizer(models.BPE(numbers, merges, unk_token="<unk>", fuse_unk=True, byte_fallback=True))
        tok.normalizer = normalizers.Replace(" ", "▁")
        tok.decoder = decoders.Sequence(
            [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
        )
        return tok


class Gpt4oTokenizer(GgufTokenizer):
    def words_to_tokens(self, numbers, merges):
        tok = Tokenizer(models.BPE(numbers, merges))
        cut = pre_tokenizers.Split(Regex(GPT_4O), "isolated")
        as_bytes = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        tok.pre_tokenizer = pre_tokenizers.Sequence([cut, as_bytes])
        tok.decoder = decoders.ByteLevel()
        return tok

    def answer(self, ids):
        """gpt-oss thinks first and then marks its answer. Empty if it did not get that far."""
        return self.after("<|channel|>final<|message|>", ids)

    def thinking(self, ids):
        return self.after("<|channel|>analysis<|message|>", ids)

    def after(self, mark, ids):
        """The text from the mark's last appearance to the end of that message."""
        mark, end = self.encode(mark), self.encode("<|end|>")[0]
        at = next((i for i in range(len(ids) - len(mark), -1, -1) if ids[i : i + len(mark)] == mark), None)
        if at is None:
            return ""
        text = ids[at + len(mark) :]
        return self.decode(text[: text.index(end)] if end in text else text)


class FolderTokenizer:
    """The same for a model's folder, through the transformers library."""

    def __init__(self, folder):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(folder)
        self.ends = {self.tok.eos_token_id}

    def chat(self, messages):
        made = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True)
        return made["input_ids"]

    def answer(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def thinking(self, ids):
        return ""
