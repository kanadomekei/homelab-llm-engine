"""The models the engine can run, and how to open one."""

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


def open_gguf(path, bits, log, chat):
    from engine.tokenizer import tokenizer

    assert bits == 4, "this file has 4-bit weights"
    Engine = model_class(path)
    e = Engine(path, log=log, **(Engine.for_chat if chat else {}))
    tok = tokenizer(e.file.meta)
    return e, tok.chat, tok.answer, tok.ends


def open_olmoe(folder, bits, log):
    from transformers import AutoTokenizer

    from engine.models.olmoe import Olmoe

    e = Olmoe(folder, log=log, bits=bits)
    tok = AutoTokenizer.from_pretrained(folder)

    def encode(messages):
        return tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True)["input_ids"]

    return (
        e,
        encode,
        lambda ids: tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
        {tok.eos_token_id},
    )


def open_model(path, bits, log, chat=False):
    """The engine, a conversation to tokens, tokens to the answer's text, and the tokens that end an answer.

    `path` is OLMoE's folder with 8 or 16 bits, or a GGUF file with 4. `chat` makes room for longer conversations.
    """
    return open_gguf(path, bits, log, chat) if path.endswith(".gguf") else open_olmoe(path, bits, log)
