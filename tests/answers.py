"""Checks how the tokenizers write tools into a prompt and sort an answer, without a GPU's work. Usage: MODELS=DIR ./run.sh tests/answers.py /models/FILE.gguf"""

import json
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
from engine.gguf import GGUF
from engine.tokenizer import tokenizer

meta = GGUF(sys.argv[1]).meta
tok, kind = tokenizer(meta), meta["general.architecture"]
harmony, qwen = kind == "gpt-oss", kind == "qwen35moe"
failed = 0


def check(name, got, want):
    global failed
    failed += got != want
    print("OK  " if got == want else f"FAIL {got!r}\n     instead of {want!r}\n    ", name, flush=True)


def sort(text, prompt=(), tools=None):
    """The pieces of an answer, those of one kind joined."""
    reader, out = tok.reader(prompt, tools), []
    for kind, piece in [
        *(p for t in (tok.encode(text) if isinstance(text, str) else text) for p in reader.add(t)),
        *reader.end(),
    ]:
        if out and out[-1][0] == kind != "call":
            out[-1][1] += piece
        else:
            out.append([kind, piece])
    return out


tool = {
    "name": "weather",
    "description": "The weather in a city",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        "required": ["city"],
    },
}
tools = [{"type": "function", "function": tool}]
arguments = {"city": '京都 "<b>"', "days": 3}
call = {"id": "c1", "function": {"name": "weather", "arguments": arguments}}
talk = [
    {"role": "system", "content": "Be kind."},
    {"role": "user", "content": "天気は？"},
    {"role": "assistant", "content": "", "reasoning_content": "I look.", "tool_calls": [call]},
    {"role": "tool", "content": "sunny", "tool_call_id": "c1"},
]
prompt = tok.chat(talk, tools)
text = tok.decode_all(prompt)
if harmony:
    written = json.dumps(arguments, ensure_ascii=False)
    call_text = (
        f"<|start|>assistant to=functions.weather<|channel|>commentary json<|message|>{written}<|call|>"
    )
    check(
        "a call and its result in the prompt",
        f'<|channel|>analysis<|message|>I look.<|end|>{call_text}<|start|>functions.weather to=assistant<|channel|>commentary<|message|>"sunny"<|end|><|start|>assistant'
        in text,
        True,
    )
    answer = "<|channel|>analysis<|message|>考える😀<|end|><|start|>assistant<|channel|>final<|message|>晴れ😀です<|return|>"
    check(
        "thoughts and an answer", sort(answer, prompt), [["thinking", "考える😀"], ["answer", "晴れ😀です"]]
    )
    answer = f"<|channel|>analysis<|message|>hm<|end|><|start|>assistant<|channel|>commentary to=functions.weather <|constrain|>json<|message|>{written}<|call|>"
    check("a call", sort(answer, prompt), [["thinking", "hm"], ["call", "weather"], ["arguments", written]])
    check(
        "a call as in the prompt",
        sort(call_text.removeprefix("<|start|>assistant"), prompt),
        [["call", "weather"], ["arguments", written]],
    )
    check(
        "a call on demand",
        sort([*tok.begin_call("weather"), *tok.encode("{}<|call|>")]),
        [["call", "weather"], ["arguments", "{}"]],
    )
    check("how much to think", "Reasoning: high" in tok.decode_all(tok.chat(talk[:2], effort="high")), True)
    two = [
        *talk[:2],
        {"role": "assistant", "content": "", "tool_calls": [call, call | {"id": "c2"}]},
        talk[3],
        talk[3] | {"tool_call_id": "c2", "content": "rain"},
    ]
    text = tok.decode_all(tok.chat(two, tools))
    check(
        "two calls in one message",
        [text.count(call_text), text.index('"sunny"') < text.rindex(call_text) < text.index('"rain"')],
        [2, True],
    )
elif qwen:
    tags = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in arguments.items())
    call_text = f"<tool_call>\n<function=weather>\n{tags}</function>\n</tool_call>"
    called = [["call", "weather"], ["arguments", json.dumps(arguments, ensure_ascii=False)]]
    check(
        "a call and its result in the prompt",
        f"<think>\nI look.\n</think>\n\n{call_text}<|im_end|>\n<|im_start|>user\n<tool_response>\nsunny\n</tool_response>"
        in text,
        True,
    )
    check("the prompt opens a thought", text.endswith("<|im_start|>assistant\n<think>\n"), True)
    check("its marks are single tokens", len(tok.encode("<think></think><tool_call></tool_call>")), 4)
    answer = "考える😀\n\nそして\n</think>\n\n晴れ😀です\n\n- a\n<|im_end|>"
    check(
        "thoughts and an answer",
        sort(answer, prompt),
        [["thinking", "考える😀\n\nそして"], ["answer", "晴れ😀です\n\n- a\n"]],
    )
    check(
        "a call", sort(f"hm\n</think>\n\n{call_text}<|im_end|>", prompt, tools), [["thinking", "hm"], *called]
    )
    check("two calls", sort(f"</think>\n\n{call_text}\n{call_text}", prompt, tools), called * 2)
    plain = tok.chat(talk[:2], tools, "none")
    check("no thought", tok.decode_all(plain).endswith("assistant\n<think>\n\n</think>\n\n"), True)
    check("an answer", sort("晴れ😀です<|im_end|>", plain), [["answer", "晴れ😀です"]])
    end = tok.encode("<parameter=city>\n3\n</parameter>\n</function>\n</tool_call>")
    for name, before in ("a call on demand", plain), ("a call on demand instead of a thought", prompt):
        got = sort([*tok.begin_call("weather", before), *end], before, tools)
        check(name, got, [["call", "weather"], ["arguments", '{"city": "3"}']])
    lines = "<tool_call><function=f>\n<parameter=a>\n\n  x\n\n</parameter>\n<parameter=b>\n[1, 2]\n</parameter></function></tool_call>"
    check(
        "lines in an argument, and no types",
        json.loads(sort(lines, plain)[1][1]),
        {"a": "\n  x\n", "b": [1, 2]},
    )
else:
    written = '{city:<|"|>京都 "<b>"<|"|>,days:3}'
    call_text = f"<|tool_call>call:weather{written}<tool_call|>"
    check(
        "a call and its result in the prompt",
        f'{call_text}<|tool_response>response:weather{{value:<|"|>sunny<|"|>}}<tool_response|>' in text,
        True,
    )
    check(
        "no thought",
        text and tok.decode_all(tok.chat(talk[:2])).endswith("<|turn>model\n<|channel>thought\n<channel|>"),
        True,
    )
    check("its marks are single tokens", len(tok.encode("<|channel>thought\n<channel|>")), 4)
    plain = tok.chat(talk[:2], tools)
    check("an answer", sort("晴れ😀です<turn|>", plain), [["answer", "晴れ😀です"]])
    check(
        "a call",
        [[k, json.loads(t) if k == "arguments" else t] for k, t in sort(call_text, plain)],
        [["call", "weather"], ["arguments", arguments]],
    )
    deep = '<|tool_call>call:f{a:[1,<|"|>x,y<|"|>,{b:null}],c:{d:true,e:-1.5},g:[],h:{}}<tool_call|>'
    check(
        "nested arguments",
        json.loads(sort(deep, plain)[1][1]),
        {"a": [1, "x,y", {"b": None}], "c": {"d": True, "e": -1.5}, "g": [], "h": {}},
    )
    check("two calls", [k for k, _ in sort(call_text * 2, plain)], ["call", "arguments"] * 2)
    check(
        "a broken call",
        sort("<|tool_call>call:f{a:[1<tool_call|>", plain),
        [["call", "f"], ["arguments", "{a:[1"]],
    )
    thinking = tok.chat(talk[:2], effort="medium")
    check(
        "thoughts and an answer",
        sort("<|channel>thought\n考える😀<channel|>晴れ", thinking),
        [["thinking", "考える😀"], ["answer", "晴れ"]],
    )
    after = tok.chat(talk, tools, effort="medium")
    check("thoughts after a tool", sort("hm<channel|>晴れ", after), [["thinking", "hm"], ["answer", "晴れ"]])
    check(
        "a call on demand",
        sort([*tok.begin_call("weather"), *tok.encode("}<tool_call|>")]),
        [["call", "weather"], ["arguments", "{}"]],
    )
long = "日本語と English 😀👨‍👩‍👧 mixed.\n" * 40
begin = "<|channel|>final<|message|>" if harmony else ""
check("a long text, piece by piece", sort(begin + long), [["answer", long]])
odd = long + "\x00\x7f\u3000\u00ad  \t\r\n<0x41> Ġ"
check("the bytes of every token", b"".join(map(tok.bytes_of, tok.encode(odd))).decode(), odd)
print("FAIL" if failed else "OK")
sys.exit(bool(failed))
