"""The models the engine can run from a GGUF file."""

from engine.gguf import GGUF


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
