"""The models the engine can run. Each file in families/ puts one together from our parts in graph/ and MAX's, with a GGUF file's weights;
`python -m models` saves it for the engine. Which family a file belongs to says format/families.json."""

from importlib import import_module

from models.agreed import FAMILIES


def definition_of(path):
    """What puts a GGUF file's model together."""
    from models.gguf.file import GGUF

    kind = GGUF(path).meta["general.architecture"]
    if kind not in FAMILIES:
        raise SystemExit(f"no engine for {kind!r} yet; there is one for {', '.join(FAMILIES)}")
    file, name = FAMILIES[kind]["definition"].split(".")
    return getattr(import_module(f"models.families.{file}"), name)
