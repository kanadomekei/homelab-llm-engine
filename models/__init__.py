"""The models the engine can run. Each file in families/ puts one together from our parts in shared/ and MAX's, with a GGUF file's weights; `python -m models` saves it for the engine."""

from importlib import import_module

# general.architecture in the file -> the file in families/ and its class
FAMILIES = {
    "gemma4": ("gemma4", "Gemma4"),
    "gpt-oss": ("gpt_oss", "GptOss"),
    "qwen35moe": ("qwen36", "Qwen36"),
    "qwen4exp": ("qwen4", "Qwen4"),
    "lfm2moe": ("lfm25", "Lfm25"),
    "inkling2_loop": ("inkling", "Inkling"),
}


def model_class(path):
    """What puts a GGUF file's model together."""
    from models.shared.gguf import GGUF

    kind = GGUF(path).meta["general.architecture"]
    if kind not in FAMILIES:
        raise SystemExit(f"no engine for {kind!r} yet")
    file, name = FAMILIES[kind]
    return getattr(import_module(f"models.families.{file}"), name)
