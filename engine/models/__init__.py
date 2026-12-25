"""The models the engine can run, and how to open one."""

from argparse import ArgumentParser

from engine.engine import timed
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
    if kind == "qwen35moe":
        from engine.models.qwen36 import Qwen36

        return Qwen36
    raise SystemExit(f"no engine for {kind!r} yet")


def open_model(path, bits=None, log=print, chat=None):
    """The engine and its tokenizer.

    `path` is OLMoE's folder with 8 or 16 bits, or a GGUF file with 4. `chat` (length, VRAM and RAM in MiB or None) makes
    room for a conversation of that length, gives the experts what is left, and keeps other conversations in RAM.
    """
    if path.endswith(".gguf"):
        assert bits in (None, 4), "this file has 4-bit weights"
        Engine = model_class(path)
        if not chat:
            e = Engine(path, log=log)
        else:
            length, vram, keep = chat
            e = Engine(
                path,
                log=log,
                max_len=length,
                slots="fit",
                vram=vram and vram << 20,
                keep=None if keep is None else keep << 20,
            )
            with timed(log, "warmed up"):
                e.warm_up()
        return e, tokenizer(e.file.meta)
    from engine.models.olmoe import Olmoe

    return Olmoe(path, log=log, bits=bits or 8), FolderTokenizer(path)


def settings(about):
    """What the chat and the server can be told on the command line."""
    say = ArgumentParser(description=about)
    say.add_argument("model", help="a GGUF file, or OLMoE's folder")
    say.add_argument("bits", nargs="?", type=int, help="for OLMoE: 8 or 16")
    say.add_argument("--length", type=int, default=32768, help="tokens a conversation can have (32768)")
    say.add_argument(
        "--vram", type=int, help="the most VRAM to use, in MiB (without it: what is free, less 300)"
    )
    say.add_argument(
        "--keep",
        type=int,
        help="RAM for other conversations, in MiB (without it: up to 2048, if the PC has it)",
    )
    return say
