"""Prepares a model once, so that the engine in cpu/ can run it without Python. Usage: prepare.py MODEL OUT_DIR

Python and MAX's Python library are good at putting a model together from parts, and that is all they do here. OUT_DIR gets

    graph.mef      the model as a compiled graph, with our GPU operations in it. How many experts are in VRAM, and how long a
                   conversation can be, stay open.
    weights.bin    all weights but the experts and the word table, which the engine reads from the model's own file
    tokens.bin     what turns text into tokens and back
    model.json     sizes, where everything is, and the chat template as a tree that needs no parsing any more
"""

import json
import sys
import unicodedata
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
import jinja2
import numpy as np
from max.engine import InferenceSession
from max.graph import BufferType

from engine.borrowed import memory_of
from engine.engine import Runtime
from engine.gguf import pack_k, pack_mx
from engine.layers import DELTA_MEMORY
from engine.models import model_class
from engine.modules import expert_shapes
from engine.tokenizer import MARKS, ByteTokenizer, tokenizer

VERSION = 1  # of these files; the same as in cpu/model.mojo
CHUNK = 2048  # the most tokens read at once
BUILT_FOR = 32768  # MAX's models want a length to be built; ours can be longer
FORMS = {pack_mx: "mxfp4", pack_k: "q4_k"}  # how the experts lie in the file; else Q4_0


class Pieces:
    """One file with many arrays in it, each at a multiple of 64 bytes."""

    def __init__(self, path):
        self.file, self.at = open(path, "wb"), {}

    def add(self, name, a):
        a = np.ascontiguousarray(a)
        self.file.write(bytes(-self.file.tell() % 64))
        self.at[name] = [self.file.tell(), a.size]
        self.file.write(memoryview(a).cast("B") if a.size else b"")


# The graph


def prepared(path):
    """The model as `Borrowed` makes it, but with nothing in RAM or VRAM yet."""

    class Prepared(model_class(path)):
        def __init__(self):
            from engine.gguf import GGUF

            Runtime.__init__(self)
            self.file = GGUF(path)
            self.c = self.Config(self.file)
            self.c.fixed = getattr(self.c, "fixed", [False] * self.c.layers)
            self.slots, self.spare, self.max_len = 1, CHUNK, BUILT_FOR

        def types(self):
            """The same, but with an open number of slots, and open lengths of the memories that grow with the conversation."""
            c, types = self.c, super().types()
            for l in range(c.layers):
                if not c.near[l]:
                    t = types[3 + l]
                    types[3 + l] = BufferType(t.dtype, [2, "positions", *t.shape[2:]], t.device)
            first = 3 + c.layers + 2  # before them: rows, offsets, start, memories, state, one
            for i in range(first, len(types), 4):
                for j in (i, i + 1):
                    t = types[j]
                    types[j] = BufferType(t.dtype, ["slots", *t.shape[1:]], t.device)
            return types

    return Prepared()


def save_graph(e, weights, out):
    """Compiles the model, which needs its weights in VRAM once."""
    compiled, usual = [], InferenceSession.compile

    def compile(self, *a, **k):  # a module does not hand out what it compiled: catch it on its way
        compiled.append(usual(self, *a, **k))
        return compiled[-1]

    InferenceSession.compile = compile
    try:
        e.compile(weights)
    finally:
        InferenceSession.compile = usual
    compiled[-1].export_mef(out)


# The text


def tree(x):
    """A parsed template as lists: [kind, field...], in the order of jinja2's own fields."""
    if isinstance(x, jinja2.nodes.Node):
        return [type(x).__name__, *(tree(v) for _, v in x.iter_fields(exclude=("ctx", "lineno", "environment")))]
    if isinstance(x, (list, tuple)):
        return [tree(v) for v in x]
    return x


def kinds_of_letters():
    """[first letter, kind] of every run of letters of one kind, as bits: see cpu/letters.mojo."""
    bits = {"Lu": 1, "Lt": 1, "Ll": 2, "Lm": 4, "Lo": 4, "Mn": 8, "Mc": 8, "Me": 8, "Nd": 16, "Nl": 16, "No": 16}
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


def save_tokens(tok, meta, out):
    """tokens.bin, and what model.json says about it. Tokens are saved as the bytes that they write."""
    words = meta["tokenizer.ggml.tokens"]
    kinds = meta["tokenizer.ggml.token_type"]
    numbers = {w: i for i, w in enumerate(words)}
    marks = [i for i, k in enumerate(kinds) if k in MARKS]
    special = set(marks)
    in_bytes = isinstance(tok, ByteTokenizer)
    text = [w.encode() if i in special else tok.to_bytes(w) for i, w in enumerate(words)]
    pieces, u32 = Pieces(out), lambda x: np.array(x, np.uint32)
    pieces.add("text", np.frombuffer(b"".join(text), np.uint8))
    pieces.add("ends", u32(np.cumsum([len(t) for t in text])))
    pieces.add("marks", u32(marks))
    merges = (p.split(" ", 1) for p in meta["tokenizer.ggml.merges"])
    pieces.add("merges", u32([(numbers[a], numbers[b], numbers[a + b]) for a, b in merges]).reshape(-1))
    if in_bytes:
        letters = {b: letter for letter, b in tok.BYTES.items()}
        pieces.add("bytes", u32([numbers[letters[b]] for b in range(256)]))
        pieces.add("letters", u32([]))
        pieces.add("kinds", u32(kinds_of_letters()))
    else:
        pieces.add("bytes", u32([numbers[f"<0x{b:02X}>"] for b in range(256)]))
        pieces.add("letters", u32([(ord(w), i) for i, w in enumerate(words) if len(w) == 1]).reshape(-1))
    nfc = bool(meta.get("tokenizer.ggml.normalizer.nfc"))
    for name, a in composing().items() if nfc else ():
        pieces.add(name, u32(a))
    efforts = ("none", "low", "medium", "high")
    env = tok.template.environment
    return {
        "arrays": pieces.at,
        "style": {"GemmaTokenizer": "gemma", "Gpt4oTokenizer": "gpt-oss", "QwenTokenizer": "qwen"}[type(tok).__name__],
        "nfc": nfc,
        "bos": tok.bos,
        "ends": sorted(tok.ends),
        "answer_ends": sorted(tok.answer_ends),
        "efforts": {"": tok.settings(None)} | {e: tok.settings(e) for e in efforts},
        "usual": tok.usual,
        "template": tree(env.parse(meta["tokenizer.chat_template"])),
    }


# All together


def main(path, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.json").unlink(missing_ok=True)  # written last: without it the folder is not complete
    e = prepared(path)
    f, c = e.file, e.c
    e.words_scale = type(e).words_scale
    print("reading the weights", flush=True)
    weights, pieces = e.weights(), Pieces(out / "weights.bin")
    for name, a in weights.items():
        pieces.add(name, a)
    pieces.file.close()
    about = {"weights": {name: at for name, (at, _) in pieces.at.items()}}
    about["weight_bytes"] = sum(a.nbytes for a in weights.values())
    print("compiling", flush=True)
    save_graph(e, weights, out / "graph.mef")

    def tensor(name):
        shape, kind, at = f.at[name]
        return {"at": f.base + at, "rows": int(np.prod(shape[:-1])), "columns": shape[-1], "kind": kind}

    memories = [memory_of(c, l, BUILT_FOR, CHUNK) for l in range(c.layers)]
    about |= {
        "version": VERSION,
        "file_size": Path(path).stat().st_size,
        "chunk": CHUNK,
        "layers": c.layers,
        "dim": c.dim,
        "vocab": c.vocab,
        "experts": c.experts,
        "window": c.window,
        "near": [bool(n) for n in c.near[: c.layers]],
        "fixed": DELTA_MEMORY if any(c.fixed) else 0,
        # [keys and values, positions, heads, numbers of a head], with 0 positions where they grow with the conversation
        "memories": [shape if len(shape) == 1 else [2, shape[1] if c.near[l] else 0, *shape[2:]] for l, (_, shape) in enumerate(memories)],
        "working": e.working,
        "words": tensor("token_embd.weight"),
        "words_scale": float(e.words_scale),
        "form": FORMS.get(e.pack, "q4_0"),
        "expert_shapes": [list(s) for s in expert_shapes(c)],
        "expert_files": [[[tensor(n) for n in names] for names in e.expert_files(l)] for l in range(c.layers)],
        "tokens": save_tokens(tokenizer(f.meta), f.meta, out / "tokens.bin"),
    }
    (out / "model.json").write_text(json.dumps(about, ensure_ascii=False))
    print(f"ready: {out}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
