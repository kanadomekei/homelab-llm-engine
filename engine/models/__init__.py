"""The models the engine can run, and how to open one."""

from engine.gguf import GGUF
from engine.tokenizer import FolderTokenizer, tokenizer


def model_class(path):
    """Which engine a GGUF file needs."""
    kind = GGUF(path).meta["general.architecture"]
    if kind == "gemma4":
        from engine.models.gemma4 import Gemma4

        return Gemma4
    if kind == "gpt-oss":
        from engine.models.gpt_oss import GptOss

        return GptOss
    raise SystemExit(f"no engine for {kind!r} yet")


def open_model(path, bits=None, log=print, chat=False):
    """The engine and its tokenizer.

    `path` is OLMoE's folder with 8 or 16 bits, or a GGUF file with 4. `chat` makes room for longer conversations.
    """
    if path.endswith(".gguf"):
        assert bits in (None, 4), "this file has 4-bit weights"
        Engine = model_class(path)
        e = Engine(path, log=log, **(Engine.for_chat if chat else {}))
        return e, tokenizer(e.file.meta)
    from engine.models.olmoe import Olmoe

    return Olmoe(path, log=log, bits=bits or 8), FolderTokenizer(path)
