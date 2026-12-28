"""Records how a model's own tokenizer and chat template turn texts and conversations into tokens, for test_text.mojo and
cli/src/template.rs.

Usage: pixi run cases MODEL.gguf TOKENIZER.json NAME      writes tests/cases/NAME.json, for all files whose names begin so

TOKENIZER.json is the one that the model's makers have published with it. The texts and conversations are those of the other models'
cases. How answers are sorted differs from family to family: those cases are written out here, as (what the model writes, the pieces).
"""

import json
import sys
from pathlib import Path

import jinja2
import jinja2.ext
import jinja2.sandbox
from tokenizers import Tokenizer

from models.shared.gguf import Part
from models.shared.tokens import family

CASES = Path(__file__).resolve().parents[2] / "tests/cases"
SOURCE = CASES / "Qwen3.6-35B-A3B-Q4_K_M.json"

THINK, ANSWER, CALL, ARGUMENTS = "thinking", "answer", "call", "arguments"
READ = {
    "lfm": [
        ("Hm.</think>Yes.", [[THINK, "Hm."], [ANSWER, "Yes."]]),
        ("\nHm.\n\nSo\n</think>\n\nYes.\n", [[THINK, "Hm.\n\nSo"], [ANSWER, "Yes.\n"]]),
        ("Still thinking 天", [[THINK, "Still thinking 天"]]),
        ("</think>天気🌧️です", [[ANSWER, "天気🌧️です"]]),
        (
            "a</think><|tool_call_start|>[weather(city='Oslo', days=3)]<|tool_call_end|>",
            [[THINK, "a"], [CALL, "weather"], [ARGUMENTS, '{"city": "Oslo", "days": 3}']],
        ),
        (
            '</think>One moment.<|tool_call_start|>[now(), weather(city="it\'s")]<|tool_call_end|>Done',
            [
                [ANSWER, "One moment."],
                [CALL, "now"],
                [ARGUMENTS, "{}"],
                [CALL, "weather"],
                [ARGUMENTS, '{"city": "it\'s"}'],
                [ANSWER, "Done"],
            ],
        ),
        (
            "</think><|tool_call_start|>[f(a=True, b=None, c=-1.5, d=[1, 'x', {'k': False}], e={\"k\": [true, null]})]<|tool_call_end|>",
            [
                [CALL, "f"],
                [
                    ARGUMENTS,
                    '{"a": true, "b": null, "c": -1.5, "d": [1, "x", {"k": false}], "e": {"k": [true, null]}}',
                ],
            ],
        ),
        (
            "</think><|tool_call_start|>[f(a='x\\ny \\'q\\' \\\\ 天', b='(,)=]')]<|tool_call_end|>",
            [[CALL, "f"], [ARGUMENTS, json.dumps({"a": "x\ny 'q' \\ 天", "b": "(,)=]"}, ensure_ascii=False)]],
        ),
        (  # cut off: what was complete stays
            "</think><|tool_call_start|>[f(a=1, b='x",
            [[CALL, "f"], [ARGUMENTS, '{"a": 1}']],
        ),
        ("</think><|tool_call_start|>nonsense<|tool_call_end|>ok", [[ANSWER, "ok"]]),
    ],
    "inkling": [
        (
            "<|message_model|><|content_thinking|>Hm.\n<|end_message|><|message_model|><|content_text|>Yes.<|end_message|><|content_model_end_sampling|>",
            [[THINK, "Hm.\n"], [ANSWER, "Yes."]],
        ),
        ("<|message_model|><|content_text|>天気🌧️です<|end_message|>", [[ANSWER, "天気🌧️です"]]),
        ("<|message_model|><|content_thinking|>Still thinking 天", [[THINK, "Still thinking 天"]]),
        (
            '<|message_model|><|content_thinking|>a<|end_message|><|message_model|>weather<|content_invoke_tool_json|>{"name":"weather","args":{"city":"Oslo","days":3}}<|end_message|><|content_model_end_sampling|>',
            [[THINK, "a"], [CALL, "weather"], [ARGUMENTS, '{"city": "Oslo", "days": 3}']],
        ),
        (
            '<|message_model|><|content_text|>One moment.<|end_message|><|message_model|>now<|content_invoke_tool_json|>{"name":"now","args":{}}<|end_message|><|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{"a":[1,null,"天 \\"}"]}}<|end_message|><|message_model|><|content_text|>Done',
            [
                [ANSWER, "One moment."],
                [CALL, "now"],
                [ARGUMENTS, "{}"],
                [CALL, "f"],
                [ARGUMENTS, '{"a": [1, null, "天 \\"}"]}'],
                [ANSWER, "Done"],
            ],
        ),
        (  # cut off
            '<|message_model|><|content_text|>So:<|end_message|><|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{"a":',
            [[ANSWER, "So:"]],
        ),
        (
            "<|message_model|>f<|content_invoke_tool_json|>nonsense<|end_message|><|message_model|><|content_text|>ok",
            [[ANSWER, "ok"]],
        ),
    ],
}
BEGIN = {
    "inkling": '<|message_model|>weather<|content_invoke_tool_json|>{"name":"weather","args":',
    "lfm": "</think><|tool_call_start|>[weather(",
    "qwen": "</think>\n\n<tool_call>\n<function=weather>\n",
}


class Generation(jinja2.ext.Extension):
    """{% generation %} ... {% endgeneration %} in a template marks what the model wrote, for training. Here it changes nothing."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(["name:endgeneration"], drop_needle=True)


def main(gguf, tokenizer, name):
    meta = Part(gguf).meta
    kind = family(meta)()
    tok = Tokenizer.from_file(tokenizer)
    assert [tok.id_to_token(i) for i in range(tok.get_vocab_size())] == meta["tokenizer.ggml.tokens"][
        : tok.get_vocab_size()
    ]
    encode = lambda text: tok.encode(text, add_special_tokens=False).ids
    environment = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", Generation]
    )
    # as in Hugging Face's transformers: letters stay as they are, and keys in their order
    environment.filters["tojson"] = lambda x, **more: json.dumps(x, ensure_ascii=False, **more)

    def fail(problem):
        raise jinja2.TemplateError(problem)

    environment.globals["raise_exception"] = fail
    template = environment.from_string(meta["tokenizer.chat_template"])
    end = meta["tokenizer.ggml.eos_token_id"]
    bos = meta["tokenizer.ggml.tokens"][meta.get("tokenizer.ggml.bos_token_id", end)]
    source = json.loads(SOURCE.read_text())

    def chat(messages, tools, effort):
        given = kind.settings(effort or None) | ({"tools": tools} if tools else {})
        messages = [m | {"content": m.get("content") or ""} for m in messages]
        try:
            text = template.render(messages=messages, add_generation_prompt=True, bos_token=bos, **given)
        except jinja2.TemplateError:
            return None, None  # it refuses them
        return text, encode(text)

    ask = lambda tools, effort: chat([{"role": "user", "content": "x"}], tools, effort)[1]
    prompt = ask(None, None)
    if kind.style == "qwen":  # the source's own cases, whose prompts end inside a thought or after it
        inside = lambda ids: ids[-2:] == encode("<think>\n")
        read = [
            [ids, ask(tools, None if inside(before) else "none"), tools, pieces]
            for ids, before, tools, pieces in source["read"]
        ]
    else:
        read = [[encode(text), prompt, [], pieces] for text, pieces in READ[kind.style]]
    out = {
        "encode": [[text, encode(text)] for text, _ in source["encode"]],
        "chat": [[*case[:3], *chat(*case[:3])] for case in source["chat"]],
        "read": read,
        "begin": [[prompt, encode(BEGIN[kind.style])]],
    }
    path = CASES / f"{name}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(path, {k: len(v) for k, v in out.items()})


main(*sys.argv[1:])
