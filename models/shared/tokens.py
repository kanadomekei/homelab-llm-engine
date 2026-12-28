"""What turns text into tokens and back, taken out of a GGUF file for the engine: the tokens, how to cut a text; and for the CLI, the chat template."""

import json
import re
import unicodedata

import numpy as np

MARKS = 3, 4  # GGUF's types of the tokens that are not text
# How to pick the next word where a model's file does not say what suits it; the same as llama.cpp's
USUAL = {"temperature": 0.8, "top_k": 40, "top_p": 0.95, "min_p": 0.05}


def usual(meta):
    """What a GGUF file recommends for its model."""
    names = {"temperature": "temp"}
    found = {k: meta.get(f"general.sampling.{names.get(k, k)}") for k in USUAL}
    if all(v is None for v in found.values()):
        return USUAL
    return {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0} | {
        k: v for k, v in found.items() if v is not None
    }


# The families. Each says which marks end an answer besides the file's own, what a token's word stands for, and the template's names
# for how much to think: None leaves it to the model, else "none", "low", "medium" or "high".


class Gemma:
    style = "gemma"
    END_MARKS = ("<|tool_response>",)  # it waits for the tools' answers

    def to_bytes(self, word):
        if len(word) == 6 and word.startswith("<0x"):
            return bytes([int(word[3:5], 16)])
        return word.replace("▁", " ").encode()

    def settings(self, effort):
        return {"enable_thinking": effort not in (None, "none")}


class InBytes:
    """Tokens are written in letters that stand for bytes."""

    WHOLES = False  # a word that is a token becomes this token, even if joining its parts does not lead to it

    # the letters that stand for the bytes 0 to 255: themselves if they can be seen, else the next free one from 256 on
    SEEN = [*range(33, 127), *range(161, 173), *range(174, 256)]
    BYTES = {chr(b): b for b in SEEN} | {
        chr(256 + i): b for i, b in enumerate(sorted(set(range(256)) - set(SEEN)))
    }

    def to_bytes(self, word):
        return bytes(self.BYTES[letter] for letter in word)


class GptOss(InBytes):
    style = "gpt-oss"
    END_MARKS = ("<|call|>",)

    def settings(self, effort):
        return {"reasoning_effort": "low" if effort == "none" else effort} if effort else {}


class Qwen(InBytes):
    """Qwen3.5 and 3.6."""

    style = "qwen"
    END_MARKS = ("<|endoftext|>",)

    def settings(self, effort):
        return {"enable_thinking": effort != "none"} if effort else {}


class Qwen4(Qwen):
    def settings(self, effort):
        return {"reasoning_effort": {"none": "off", "medium": "high"}.get(effort, effort)} if effort else {}


class Lfm(InBytes):
    """LFM2.5. It always thinks."""

    style = "lfm"
    END_MARKS = ()

    def settings(self, effort):
        return {}


class Inkling(InBytes):
    style = "inkling"
    END_MARKS = ()
    WHOLES = True

    def settings(self, effort):
        return {"reasoning_effort": effort} if effort else {}


FAMILIES = {
    ("gpt2", "gpt-4o"): GptOss,
    ("gpt2", "qwen35"): Qwen,
    ("gpt2", "qwen4"): Qwen4,
    ("gpt2", "lfm2"): Lfm,
    ("gpt2", "inkling2"): Inkling,
    ("gemma4", None): Gemma,
}


def family(meta):
    """The one a GGUF file asks for."""
    kind = meta["tokenizer.ggml.model"], meta.get("tokenizer.ggml.pre")
    found = FAMILIES.get(kind) or FAMILIES.get((kind[0], None))
    assert found, f"no tokenizer for {kind}"
    return found


def marks_of(meta):
    """The tokens that are not text."""
    return [i for i, k in enumerate(meta["tokenizer.ggml.token_type"]) if k in MARKS]


# The chat template


def save_chat(meta, path):
    """What the CLI needs to make one text of a conversation (cli/src/template.rs)."""
    kind = family(meta)()
    words, end = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.eos_token_id"]
    about = {
        "style": kind.style,
        "marks": [words[i] for i in marks_of(meta) if words[i]],
        "bos": words[meta.get("tokenizer.ggml.bos_token_id", end)],
        "efforts": {"": kind.settings(None)}
        | {e: kind.settings(e) for e in ("none", "low", "medium", "high")},
        # {% generation %} ... {% endgeneration %} marks what the model wrote, for training. Here it changes nothing
        "template": re.sub(
            r"(\{%[-+]?\s*)(end)?generation(?=\s*[-+]?%\})",
            lambda found: found[1] + ("endif" if found[2] else "if true"),
            meta["tokenizer.chat_template"],
        ),
    }
    path.write_text(json.dumps(about, ensure_ascii=False))


# Letters


def kinds_of_letters():
    """[first letter, kind] of every run of letters of one kind, as bits: see engine/text/letters.mojo."""
    bits = {
        "Lu": 1,
        "Lt": 1,
        "Ll": 2,
        "Lm": 4,
        "Lo": 4,
        "Mn": 8,
        "Mc": 8,
        "Me": 8,
        "Nd": 16,
        "Nl": 16,
        "No": 16,
    }
    runs, last = [], None
    for i in range(0x110000):
        c = chr(i)
        kind = 32 if c.isspace() and not 0x1C <= i <= 0x1F else bits.get(unicodedata.category(c), 0)
        if kind != last:
            runs += [i, kind]
            last = kind
    return runs


def composing():
    """What NFC needs: [letter, first part, second part or 0], [first, second, whole] and [mark, its class]."""
    parts, whole, classes = [], [], []
    for i in range(0x110000):
        c = chr(i)
        if kind := unicodedata.combining(c):
            classes += [i, kind]
        made = unicodedata.decomposition(c)
        if made and made[0] != "<":
            a, b = ([int(p, 16) for p in made.split()] + [0])[:2]
            parts += [i, a, b]
            if b and unicodedata.normalize("NFC", chr(a) + chr(b)) == c:
                whole += [a, b, i]
    return {"parts": parts, "wholes": whole, "classes": classes}


def unreachable(words, marks, merges):
    """The words that do not come out when their letters are joined in the order that the model has learned."""
    ranks = {}
    for i, merge in enumerate(merges):
        ranks.setdefault(tuple(merge.split(" ", 1)), i)
    out = []
    for i, word in enumerate(words):
        parts = [] if i in marks else list(word)
        while len(parts) > 1:
            rank, at = min((ranks.get(pair, len(ranks)), k) for k, pair in enumerate(zip(parts, parts[1:])))
            if rank == len(ranks):
                out.append(i)
                break
            parts[at : at + 2] = [parts[at] + parts[at + 1]]
    return out


# All of it


def save_tokens(meta, pieces):
    """Adds the arrays to `pieces`; returns what tokens.json says about them. Tokens are saved as the bytes that they write."""
    kind = family(meta)()
    words = meta["tokenizer.ggml.tokens"]
    numbers = {w: i for i, w in enumerate(words)}
    marks = marks_of(meta)
    special, u32 = set(marks), lambda x: np.array(x, np.uint32)
    text = [w.encode() if i in special else kind.to_bytes(w) for i, w in enumerate(words)]
    pieces.add("text", np.frombuffer(b"".join(text), np.uint8))
    pieces.add("ends", u32(np.cumsum([len(t) for t in text])))
    pieces.add("marks", u32(marks))
    merges = (p.split(" ", 1) for p in meta["tokenizer.ggml.merges"])
    pieces.add("merges", u32([(numbers[a], numbers[b], numbers[a + b]) for a, b in merges]).reshape(-1))
    if isinstance(kind, InBytes):
        letters = {b: letter for letter, b in kind.BYTES.items()}
        pieces.add("bytes", u32([numbers[letters[b]] for b in range(256)]))
        pieces.add("letters", u32([]))
        if kind.WHOLES:
            pieces.add("whole_words", u32(unreachable(words, special, meta["tokenizer.ggml.merges"])))
        pieces.add("kinds", u32(kinds_of_letters()))
    else:
        pieces.add("bytes", u32([numbers[f"<0x{b:02X}>"] for b in range(256)]))
        pieces.add("letters", u32([(ord(w), i) for i, w in enumerate(words) if len(w) == 1]).reshape(-1))
    nfc = bool(meta.get("tokenizer.ggml.normalizer.nfc"))
    for name, a in composing().items() if nfc else ():
        pieces.add(name, u32(a))
    end = meta["tokenizer.ggml.eos_token_id"]
    ends = {end, meta.get("tokenizer.ggml.eot_token_id", end)}
    more = {numbers[mark] for mark in kind.END_MARKS}
    return {
        "arrays": pieces.at,
        "style": kind.style,
        "nfc": nfc,
        "ends": sorted(ends | more),
        "answer_ends": sorted(ends - more),
        "usual": usual(meta),
    }
