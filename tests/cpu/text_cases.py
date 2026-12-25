"""Writes what the Python tokenizer, templates and readers do with many texts, for test_text.mojo to compare. Usage: text_cases.py MODEL OUT.json"""

import json
import random
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[0] = str(ROOT)
from engine.gguf import GGUF
from engine.tokenizer import tokenizer

tok = tokenizer(GGUF(sys.argv[1]).meta)
rng = random.Random(0)
cases = {"encode": [], "chat": [], "read": [], "begin": []}

# Texts: real ones, and random ones from every corner of Unicode

real = [p.read_text() for p in [*ROOT.glob("docs/*.md"), *ROOT.glob("engine/*.py"), *ROOT.glob("engine/gpu/*.mojo")]]
odd = [
    "", " ", "  ", "\n", " \n \n  x", "a\r\n\r\nb", "\t\tx  y   ", "It's WE'LL they'Re 'S 'ſ 'x don't", "I'M'll''s", "12345678 1,234.5 ½²٣٤",
    "CamelCaseHTTPServer aB Ab AB aBC ÀÉb", "Привет, МИР! Ça va? ǅabc", "한국어 텍스트 각 ᄒ", "が ぱ ｶﾞ e\u0301\u0327 a\u0327\u0301 \u0344 \u1100\u1161\u11a8 \u212b",
    "日本語と English 😀👨‍👩‍👧 mixed.", "\x00\x7f\u3000\u00ad \u200b\u2028x\u0085y\u00a0z\u1680", "<0x41> Ġ ▁ a▁b", "//path/to\n//x \n/ ...\r\n/", "a_b-c=d;{e}", "   \n   indented\n\n\n\nend   ",
    "x" * 300, "あ" * 300, "-" * 200, " " * 200, "\n" * 100, "\u0301abc", "a\u0301B\u0301c", "e\u0301" * 50,
]  # fmt: skip
marks = sorted(w for w in tok.marks if w)[:200]


def some(n):
    kinds = [(32, 127), (0xA0, 0x250), (0x300, 0x370), (0x370, 0x530), (0x590, 0x700), (0x900, 0x980), (0x1100, 0x1200), (0x2000, 0x2070), (0x3040, 0x3100), (0x4E00, 0x4F00), (0xAC00, 0xAD00), (0x1F300, 0x1F650)]
    out = []
    for _ in range(n):
        r = rng.random()
        if r < 0.3:
            out.append(rng.choice([" ", "\n", "\t", "\r\n", "'", "'s", "  ", "/", "1", "."]))
        elif r < 0.33:
            out.append(rng.choice(marks))
        else:
            out.append(chr(rng.randrange(*rng.choice(kinds))))
    return "".join(out)


texts = real + odd + [some(rng.randrange(1, 60)) for _ in range(3000)]
texts += [unicodedata.normalize("NFD", t) for t in real[:5]]
every = [chr(i) for i in range(0x110000) if not 0xD800 <= i < 0xE000]
texts += ["a".join(every[i : i + 4000]) for i in range(0, len(every), 4000) if i < 0x30000 or 0xE0000 <= i < 0xE1000]
cases["encode"] = [[t, tok.encode(t)] for t in texts]

# Conversations

tool = {
    "name": "weather",
    "description": "The weather in a city",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "its 名前"},
            "days": {"type": "integer", "default": 3},
            "unit": {"type": "string", "enum": ["C", "F"], "default": "C"},
            "places": {"type": "array", "items": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number", "nullable": True}}, "required": ["x"]}},
            "tags": {"type": "array", "items": {"type": "string"}, "description": "words"},
            "any": {"type": "array"},
            "either": {"oneOf": [{"type": "string"}, {"type": "object", "properties": {"b": {"type": "boolean"}}, "description": "d"}], "description": "e"},
            "more": {"type": ["string", "null"]},
            "deep": {"type": "object", "properties": {"a": {"type": "string", "description": "in"}}, "additionalProperties": False},
        },
        "required": ["city"],
    },
}
empty = {"name": "now", "description": "", "parameters": {}}
none = {"name": "nothing", "description": "Does nothing", "parameters": {"type": "object", "properties": {}}}
tools = [{"type": "function", "function": f} for f in (tool, empty, none)]
values = {"city": '京都 "<b>"', "days": 3, "x": 1.5, "ok": True, "no": None, "list": [1, "two", {"three": [3]}], "obj": {"B": 1, "a": "x\ny"}, "e": ""}


def call(i, arguments):
    return {"id": f"c{i}", "function": {"name": rng.choice(["weather", "now"]), "arguments": arguments}}


def conversation():
    out, i = [], 0
    if rng.random() < 0.5:
        out.append({"role": rng.choice(["system", "system", "developer"]), "content": rng.choice(["Be kind.", "  親切に。\n", ""])})
    for _ in range(rng.randrange(1, 5)):
        out.append({"role": "user", "content": rng.choice(["天気は？", " hi \n", "a <b> & 'c' \"d\" \\ {{x}}", "x" * 50, "", some(20)])})
        if rng.random() < 0.6:
            for _ in range(rng.randrange(1, 3)):
                calls = [call(i + k, {k: v for k, v in values.items() if rng.random() < 0.5}) for k in range(rng.randrange(1, 4))]
                m = {"role": "assistant", "content": rng.choice(["", "I look.", None]), "tool_calls": calls}
                if rng.random() < 0.5:
                    m["reasoning_content"] = rng.choice(["Hm.\nI look.", "", "考える"])
                out.append(m)
                for k in range(len(calls)):
                    if rng.random() < 0.9:
                        out.append({"role": "tool", "content": rng.choice(["sunny", '{"a": 1}', "", "line\nline"]), "tool_call_id": f"c{i + k}"})
                i += len(calls)
        if rng.random() < 0.8:
            m = {"role": "assistant", "content": rng.choice(["晴れです。", "<think>\nhm\n</think>\n\nok", " a \n\n", "<|channel>thought\nx<channel|>y"])}
            if rng.random() < 0.3:
                m["reasoning_content"] = "I thought."
            out.append(m)
    if rng.random() < 0.7:
        out.append({"role": "user", "content": "もう一つ"})
    return out


for _ in range(600):
    messages, given = conversation(), rng.choice([None, None, tools, tools[:1], tools[1:]])
    effort = rng.choice([None, "none", "low", "medium", "high"])
    try:
        ids = tok.chat(messages, given, effort)
    except Exception as problem:
        ids = str(problem)
    cases["chat"].append([messages, given, effort or "", ids])


# Answers


def pieces(ids, prompt, given):
    reader, out = tok.reader(prompt, given), []
    for kind, piece in [*(p for t in ids for p in reader.add(t)), *reader.end()]:
        if out and out[-1][0] == kind != "call":
            out[-1][1] += piece
        else:
            out.append([kind, piece])
    return out


bits = [
    "hm", "\n", "\n\n", "晴れ😀です", " ", "x\n\n", "👨‍👩‍👧", "é", "- a\n", "<b>", "{", "}", "weather", "city:", ",", "null", "True", "[1, 2]", "3", "thought\n", "thou", '"', ":",
    '<|"|>', "call:weather{", 'city:<|"|>京都 "<b>"<|"|>,days:3}', "a:[1,<|\"|>x,y<|\"|>,{b:null}],c:{d:true,e:-1.5},g:[],h:{}}", "<function=weather>\n", "</function>\n", "<function=f>",
    "<parameter=city>\n3\n</parameter>\n", "<parameter=days>\n3\n</parameter>\n", "<parameter=more>\nnull\n</parameter>", "<parameter=a>\n\n  x\n\n</parameter>\n", "<parameter=places>\n[{\"x\": 1.5}]\n</parameter>",
    "analysis", "final", "commentary", " to=functions.weather ", " to=python ", " json", "assistant", '{"city": "x"}',
]  # fmt: skip
own = {
    "GemmaTokenizer": ["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<turn|>", "<|channel>thought\n", "<|tool_call>call:weather{"],
    "Gpt4oTokenizer": ["<|channel|>", "<|message|>", "<|end|>", "<|start|>", "<|call|>", "<|return|>", "<|constrain|>", "<|channel|>final<|message|>", "<|channel|>analysis<|message|>", "<|start|>assistant<|channel|>commentary to=functions.weather <|constrain|>json<|message|>"],
    "QwenTokenizer": ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>", "<think>\n", "\n</think>\n\n", "<tool_call>\n<function=weather>\n"],
}[type(tok).__name__]  # fmt: skip
prompts = [tok.chat([{"role": "user", "content": "x"}], t, e) for t in (None, tools) for e in (None, "none", "high")]
for _ in range(3000):
    ids = tok.encode("".join(rng.choice(own if rng.random() < 0.35 else bits) for _ in range(rng.randrange(1, 14))))
    if rng.random() < 0.2:
        ids.insert(rng.randrange(len(ids) + 1), rng.randrange(1000, 100000))
    prompt, given = rng.choice(prompts), rng.choice([None, tools])
    cases["read"].append([ids, prompt, given, pieces(ids, prompt, given)])
for prompt in prompts:
    cases["begin"].append([prompt, tok.begin_call("weather", prompt)])
Path(sys.argv[2]).write_text(json.dumps(cases))
print({k: len(v) for k, v in cases.items()})
