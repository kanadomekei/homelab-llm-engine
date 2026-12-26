"""The models the engine can run. Each file in families/ puts one together from MAX's library, our parts in shared/ and a GGUF file; `python -m models` saves it for the engine."""


def model_class(path):
    """What puts a GGUF file's model together."""
    from models.shared.gguf import GGUF

    kind = GGUF(path).meta["general.architecture"]
    if kind == "gemma4":
        from models.families.gemma4 import Gemma4

        return Gemma4
    if kind == "gpt-oss":
        from models.families.gpt_oss import GptOss

        return GptOss
    if kind == "qwen35moe":
        from models.families.qwen36 import Qwen36

        return Qwen36
    if kind == "qwen4exp":
        from models.families.qwen4 import Qwen4

        return Qwen4
    if kind == "lfm2moe":
        from models.families.lfm25 import Lfm25

        return Lfm25
    raise SystemExit(f"no engine for {kind!r} yet")
