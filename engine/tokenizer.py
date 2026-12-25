"""Text to tokens and back, from what a model's GGUF file holds. No other files are needed."""

import json
from datetime import datetime

import jinja2
import jinja2.ext
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

from engine.answers import GemmaReader, HarmonyReader, QwenReader, Reader
from engine.sampling import USUAL, usual

MARKS = 3, 4  # GGUF's types of the tokens that are not text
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
# The same for Qwen3.5 and 3.6 (their tokenizer.json, Apache 2.0)
QWEN_35 = "|".join(
    [
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
        r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
        r"\p{N}",
        r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
        r"\s*[\r\n]+",
        r"\s+(?!\S)",
        r"\s+",
    ]
)


class Generation(jinja2.ext.Extension):
    """{% generation %} ... {% endgeneration %} in a template marks what the model wrote, for training. Here it changes nothing."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(["name:endgeneration"], drop_needle=True)


def _refuse(message):
    raise ValueError(message)


def tokenizer(meta):
    """The one a GGUF file asks for."""
    kind = meta["tokenizer.ggml.model"], meta.get("tokenizer.ggml.pre")
    if kind == ("gpt2", "gpt-4o"):
        return Gpt4oTokenizer(meta)
    if kind == ("gpt2", "qwen35"):
        return QwenTokenizer(meta)
    assert kind[0] == "gemma4", f"no tokenizer for {kind}"
    return GemmaTokenizer(meta)


class GgufTokenizer:
    def __init__(self, meta):
        m = lambda k: meta["tokenizer." + k]
        words = m("ggml.tokens")
        merges = [tuple(p.split(" ", 1)) for p in m("ggml.merges")]
        self.tok = self.words_to_tokens({w: i for i, w in enumerate(words)}, merges)
        control = [w for w, kind in zip(words, m("ggml.token_type")) if kind in MARKS]
        self.words, self.marks = words, set(control)
        self.usual = usual(meta)  # how to pick tokens by chance
        self.tok.add_special_tokens([AddedToken(w, special=True, normalized=False) for w in control])

        env = jinja2.Environment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", Generation]
        )
        env.filters["tojson"] = lambda x, **_: json.dumps(
            x, ensure_ascii=False
        )  # jinja2's own is for web pages
        env.globals["raise_exception"] = _refuse
        env.globals["strftime_now"] = lambda form: datetime.now().strftime(form)
        self.template = env.from_string(m("chat_template"))
        self.bos = words[m("ggml.bos_token_id")]
        self.ends = {m("ggml.eos_token_id"), meta.get("tokenizer.ggml.eot_token_id", m("ggml.eos_token_id"))}
        self.answer_ends = set(self.ends)
        self.ends |= {self.encode(mark)[0] for mark in self.END_MARKS}
        self.answer_ends -= {self.encode(mark)[0] for mark in self.END_MARKS}

    def chat(self, messages, tools=None, effort=None):
        """The tokens of a conversation, ready for the next answer.

        `messages` as in OpenAI's API: {"role": ..., "content": text}, and for tools "tool_calls" (their arguments as objects),
        "tool_call_id", and "reasoning_content" for the thoughts before a call. `tools`: their descriptions.
        `effort`: how much to think, "none", "low", "medium" or "high". None leaves it to the model.
        """
        messages = [m | {"content": m.get("content") or ""} for m in messages]
        said = self.settings(effort) | {"tools": tools} if tools else self.settings(effort)
        text = self.template.render(
            messages=self.arrange(messages), add_generation_prompt=True, bos_token=self.bos, **said
        )
        return self.encode(text)

    def settings(self, effort):
        """The template's names for them."""
        return {}

    def arrange(self, messages):
        """The messages in the form that the template expects."""
        return messages

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    def decode_all(self, ids):
        """With the marks that are not text."""
        return self.tok.decode(ids, skip_special_tokens=False)

    def bytes_of(self, token):
        """What a token writes, or None for a mark. The tokens of one character can be in the middle of it."""
        word = self.words[token]
        return None if word in self.marks else self.to_bytes(word)

    def instead_of_answer(self, tools):
        """The marks of a thought and of a call, if they can come in the place of an answer's first word."""
        return None, None

    def begin_call(self, name, prompt=()):
        """What an answer to `prompt` begins with that calls this tool."""
        raise NotImplementedError

    def reader(self, prompt=(), tools=None):
        """Sorts the tokens of one answer (answers.py). `prompt`: the tokens before it. `tools`: those it can call."""
        return self.READER(self, prompt, tools)

    def answer(self, ids):
        """The text of an answer, without what the model thought before it."""
        reader = self.reader()
        pieces = [p for token in ids for p in reader.add(token)] + reader.end()
        return "".join(text for kind, text in pieces if kind == "answer")


class GemmaTokenizer(GgufTokenizer):
    READER = GemmaReader
    END_MARKS = ("<|tool_response>",)  # it waits for the tools' answers

    def instead_of_answer(self, tools):
        return self.encode("<|channel>")[0], self.encode("<|tool_call>")[0] if tools else None

    def to_bytes(self, word):
        if len(word) == 6 and word.startswith("<0x"):
            return bytes([int(word[3:5], 16)])
        return word.replace("▁", " ").encode()

    def settings(self, effort):
        return {"enable_thinking": effort not in (None, "none")}

    def begin_call(self, name, prompt=()):
        return self.encode("<|tool_call>call:" + name + "{")

    def words_to_tokens(self, numbers, merges):
        tok = Tokenizer(models.BPE(numbers, merges, unk_token="<unk>", fuse_unk=True, byte_fallback=True))
        tok.normalizer = normalizers.Replace(" ", "▁")
        tok.decoder = decoders.Sequence(
            [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
        )
        return tok


class ByteTokenizer(GgufTokenizer):
    """For models whose tokens are written in letters that stand for bytes. CUT is how a text is cut before it looks for tokens."""

    # the letters that stand for the bytes 0 to 255: themselves if they can be seen, else the next free one from 256 on
    SEEN = [*range(33, 127), *range(161, 173), *range(174, 256)]
    BYTES = {chr(b): b for b in SEEN} | {
        chr(256 + i): b for i, b in enumerate(sorted(set(range(256)) - set(SEEN)))
    }

    def to_bytes(self, word):
        return bytes(self.BYTES[letter] for letter in word)

    def words_to_tokens(self, numbers, merges):
        tok = Tokenizer(models.BPE(numbers, merges))
        cut = pre_tokenizers.Split(Regex(self.CUT), "isolated")
        as_bytes = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        tok.pre_tokenizer = pre_tokenizers.Sequence([cut, as_bytes])
        tok.decoder = decoders.ByteLevel()
        return tok


class Gpt4oTokenizer(ByteTokenizer):
    """gpt-oss."""

    READER = HarmonyReader
    END_MARKS = ("<|call|>",)
    CUT = GPT_4O

    def settings(self, effort):
        return {"reasoning_effort": "low" if effort == "none" else effort} if effort else {}

    def begin_call(self, name, prompt=()):
        return self.encode(f"<|channel|>commentary to=functions.{name} <|constrain|>json<|message|>")

    def arrange(self, messages):
        """The template knows one call for each message, and its result right after it. Thoughts stay only before a call."""
        results = {m.get("tool_call_id"): m for m in messages if m["role"] == "tool"}
        done, out = set(), []
        for m in messages:
            calls = m.get("tool_calls") or []
            if m["role"] == "tool" and m.get("tool_call_id") in done:
                continue
            if not calls:
                out.append({k: m[k] for k in ("role", "content")})
            for i, call in enumerate(calls):
                before = (
                    "\n\n".join(t for t in (m.get("reasoning_content"), m["content"]) if t) if i == 0 else ""
                )
                out.append({"role": "assistant", "content": "", "thinking": before, "tool_calls": [call]})
                if call.get("id") in results:
                    done.add(call["id"])
                    out.append(results[call["id"]])
        return out


class QwenTokenizer(ByteTokenizer):
    """Qwen3.5 and 3.6."""

    READER = QwenReader
    END_MARKS = ("<|endoftext|>",)
    CUT = QWEN_35

    def words_to_tokens(self, numbers, merges):
        tok = super().words_to_tokens(numbers, merges)
        tok.normalizer = normalizers.NFC()
        return tok

    def settings(self, effort):
        return {"enable_thinking": effort != "none"} if effort else {}

    def instead_of_answer(self, tools):
        return None, self.encode("<tool_call>")[0] if tools else None

    def begin_call(self, name, prompt=()):
        thinking = self.READER(self, prompt).kind == "thinking"  # then the prompt has opened a thought
        return self.encode(("</think>\n\n" if thinking else "") + f"<tool_call>\n<function={name}>\n")


class FolderTokenizer:
    """The same for a model's folder, through the transformers library."""

    def __init__(self, folder):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(folder)
        self.ends, self.usual = {self.tok.eos_token_id}, USUAL

    def chat(self, messages, tools=None, effort=None):
        if tools:
            raise ValueError("this model has not learned to use tools")
        made = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True)
        return made["input_ids"]

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def reader(self, prompt=(), tools=None):
        return Reader(self)

    answer = decode
