"""Asks a running server through OpenAI's own Python library, as other programs would.

Usage: pixi run serve --disk off    and then, in another terminal,    pixi run test-server [PORT] [KEY] [MODEL]
Without "--disk off" these questions take the place of your own conversations on the SSD, which has room for four of a model.
"""

import http.client
import json
import re
import sys
import threading
import time
from os.path import commonprefix

import openai

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8090
key = sys.argv[2] if len(sys.argv) > 2 else "none"
client = openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key=key, max_retries=0, timeout=120)
wanted = sys.argv[3] if len(sys.argv) > 3 else ""
model = next(m.id for m in client.models.list().data if wanted.lower() in m.id.lower())
# Qwen thinks for thousands of tokens where the others need few
brief = {"reasoning_effort": "none"} if "qwen" in model.lower() else {}
failed = 0


def check(name, ok, seen=""):
    global failed
    failed += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {name}   {str(seen)[:160]!r}", flush=True)


def ask(messages, **more):
    """With a limit for thoughts, as some models would think for minutes where only the server is to be checked."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    more = {"extra_body": {"thinking_token_budget": 3000}} | more
    return client.chat.completions.create(model=model, messages=messages, **{"temperature": 0} | more)


def read(stream):
    """(thinking, answer, why it ended, usage, seconds to the first piece, pieces)"""
    start, first, texts, reason, usage, pieces = time.time(), None, ["", ""], None, None, 0
    for c in stream:
        usage = c.usage or usage
        for choice in c.choices:
            for i, text in enumerate(
                (getattr(choice.delta, "reasoning_content", None), choice.delta.content)
            ):
                if text:
                    first, pieces = first or time.time() - start, pieces + 1
                    texts[i] += text
            reason = choice.finish_reason or reason
    return *texts, reason, usage, first, pieces


def refused(name, status, **request):
    try:
        ask(**{"messages": "Hi", **request})
        check(name, False, "was answered")
    except openai.APIStatusError as problem:
        check(name, problem.status_code == status, problem.message)


question = "日本で一番高い山は何ですか？一言で答えてください。"
ask(
    question
)  # once before, so that the next two find the same tokens in memory: reading in other pieces rounds differently
whole = ask(question)
text = whole.choices[0].message.content
check("in one piece", "富士" in text and whole.choices[0].finish_reason == "stop", text)
thinking, answer, reason, usage, first, pieces = read(
    ask(question, stream=True, stream_options={"include_usage": True})
)
check("as a stream, the same answer", answer == text and reason == "stop" and pieces > 1, answer)
check("the usage at the end", usage and usage.completion_tokens == whole.usage.completion_tokens, usage)
talk = [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
more = ask([*talk, {"role": "user", "content": "その山の高さは？"}])
saved = more.usage.prompt_tokens_details.cached_tokens
check(
    "a conversation goes on",
    "3" in more.choices[0].message.content and saved > 10,
    f"{saved} reused, {more.choices[0].message.content}",
)
system = [
    {"role": "system", "content": "Always answer in French."},
    {"role": "user", "content": "What color is the sky?"},
]
check("a system message", "bleu" in ask(system).choices[0].message.content.lower())
parts = [
    {
        "role": "user",
        "content": [{"type": "text", "text": "Say only the word "}, {"type": "text", "text": "banana."}],
    }
]
check("text in parts", "banana" in ask(parts).choices[0].message.content.lower())
short = ask("Tell me a story.", max_tokens=12)
check(
    "max_tokens",
    short.choices[0].finish_reason == "length" and short.usage.completion_tokens == 12,
    short.usage.completion_tokens,
)
count = "Write the numbers from 1 to 9 separated by commas and nothing else."
cut = read(ask(count, stop=["5"], stream=True))
check("a stop text in a stream", "4" in cut[1] and "5" not in cut[1] and cut[2] == "stop", cut[1])
story = "Write any ten random words."  # a cat's name is always the same with a model that is sure of itself
names = [
    ask(story, temperature=1, seed=s, max_tokens=600, **brief).choices[0].message.content
    for s in (4, 1, 1, 2, 3)
]
check("chance, and the same seed", len(set(names)) > 1 and names[1] == names[2], names)
check("top_p", bool(ask(story, temperature=1, top_p=0.9, max_tokens=600, **brief).choices[0].message.content))


# tools
def tool(name, about, **parameters):
    kinds = {k: {"type": t} for k, t in parameters.items()}
    form = {"type": "object", "properties": kinds, "required": list(kinds)}
    return {"type": "function", "function": {"name": name, "description": about, "parameters": form}}


tools = [
    tool("weather", "The weather of one day in a city", city="string", day="string"),
    tool("write_file", "Writes a text file", path="string", content="string"),
]
question = "What will the weather be in Oslo tomorrow? Use the tool."
said = ask(question, tools=tools).choices[0]
calls = said.message.tool_calls or []
good = said.finish_reason == "tool_calls" and len(calls) == 1 and calls[0].function.name == "weather"
check("a call", good and json.loads(calls[0].function.arguments)["city"] == "Oslo", calls)
talk = [
    {"role": "user", "content": question},
    said.message.model_dump(exclude_none=True, include={"role", "content", "tool_calls"}),
    {"role": "tool", "tool_call_id": calls[0].id, "content": '{"sky": "snow", "degrees": -7}'},
]
after = ask(talk, tools=tools)
text = after.choices[0].message.content or ""
check(
    "its result is used",
    "snow" in text.lower() and "7" in text,
    f"{after.usage.prompt_tokens_details.cached_tokens} of {after.usage.prompt_tokens} reused; {text}",
)
name, arguments, pieces, reason, ids = "", "", 0, None, set()
wish = 'Write a file hello.py with a Python function that prints "Hello <世界>" and a loop that calls it 3 times. Use the tool.'
for c in ask(wish, tools=tools, stream=True):
    for t in c.choices[0].delta.tool_calls or []:
        name, arguments, pieces = (
            name + (t.function.name or ""),
            arguments + (t.function.arguments or ""),
            pieces + 1,
        )
        ids |= {t.id} - {None}
    reason = c.choices[0].finish_reason or reason
made = json.loads(arguments)
good = name == "write_file" and reason == "tool_calls" and len(ids) == 1 and "hello.py" in made["path"]
check("a call as a stream", good and "世界" in made["content"] and "\n" in made["content"], (pieces, made))
try:
    compile(made["content"], "hello.py", "exec")
    check("the file is a program", True)
except SyntaxError as problem:
    check("the file is a program", False, problem)
forced = (
    ask(
        "Hello! I am in Rome.", tools=tools, tool_choice={"type": "function", "function": {"name": "weather"}}
    )
    .choices[0]
    .message
)
check(
    "a call on demand",
    forced.tool_calls and "Rome" in json.loads(forced.tool_calls[0].function.arguments)["city"],
    forced.tool_calls,
)
some = ask("Hello! I am in Rome.", tools=tools, tool_choice="required").choices[0].message
check(
    "any call on demand",
    some.tool_calls and some.tool_calls[0].function.name in ("weather", "write_file"),
    some.tool_calls,
)
none = ask("Say hello.", tools=tools).choices[0]
check(
    "no call when none is needed",
    none.message.content and not none.message.tool_calls and none.finish_reason == "stop",
    none.message.content,
)

# a limit for thoughts
hard = "How many prime numbers are there between 100 and 200? Check every number. End with the number."
cut = ask(hard, reasoning_effort="high", max_tokens=1000, extra_body={"thinking_token_budget": 60}).choices[0]
thought = cut.message.reasoning_content or ""
check("a long thought is ended", "I have thought enough" in thought and len(thought) < 600, thought[-160:])
check("and the answer comes", bool(cut.message.content), cut.message.content)
cut = ask(hard, reasoning_effort="high", max_tokens=400, extra_body={"thinking_token_budget": 5000}).choices[
    0
]
check("also where max_tokens is less than the limit", bool(cut.message.content), cut.message.content)
said = ask(question, tools=tools, reasoning_effort="high", extra_body={"thinking_token_budget": 5}).choices[0]
check("and a call can follow", said.finish_reason == "tool_calls", said.message)
form = {
    "type": "json_schema",
    "json_schema": {
        "name": "n",
        "schema": {
            "type": "object",
            "properties": {"n": {"type": "integer"}},
            "required": ["n"],
            "additionalProperties": False,
        },
    },
}
made = ask(
    hard,
    reasoning_effort="high",
    response_format=form,
    max_tokens=1000,
    extra_body={"thinking_token_budget": 60},
)
made = made.choices[0].message.content or ""  # a model may want to think again and again
check("and a fixed form", made.endswith("}") and isinstance(json.loads(made)["n"], int), made)

# two conversations in turns
long = "Remember this list: " + ", ".join(f"item {n} is {n * 37 % 101}" for n in range(400)) + ". "
first = [{"role": "user", "content": long + "What is item 3? Only the number."}]
one = ask(first)
ask("Something else: " + "tell me about the sea. " * 100, max_tokens=5)
start = time.time()
first += [
    {"role": "assistant", "content": one.choices[0].message.content},
    {"role": "user", "content": "And item 5?"},
]
two = ask(first)
saved = two.usage.prompt_tokens - two.usage.prompt_tokens_details.cached_tokens
check(
    "back to an earlier conversation",
    saved < 60 and "84" in two.choices[0].message.content,
    f"{saved} of {two.usage.prompt_tokens} read, {time.time() - start:.2f} s, {two.choices[0].message.content}",
)

results = []
threads = [
    threading.Thread(
        target=lambda n=n: results.append(
            (n, ask(f"What is {n} plus 1? Only the number.").choices[0].message.content)
        )
    )
    for n in (3, 5, 7)
]
[t.start() for t in threads]
[t.join() for t in threads]
check("three at once", len(results) == 3 and all(str(n + 1) in a for n, a in results), results)

# answers in a fixed form
made = (
    ask("富士山の名前と高さを、JSONで答えて。", response_format={"type": "json_object"})
    .choices[0]
    .message.content
)
check("JSON on demand", isinstance(json.loads(made), dict), made)
schema = {
    "type": "object",
    "properties": {
        "mountains": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "metres": {"type": "integer"},
                    "country": {"enum": ["日本", "ほか"]},
                    "volcano": {"type": "boolean"},
                },
                "required": ["name", "metres", "country", "volcano"],
                "additionalProperties": False,
            },
            "minItems": 3,
            "maxItems": 3,
        }
    },
    "required": ["mountains"],
    "additionalProperties": False,
}
form = {"type": "json_schema", "json_schema": {"name": "mountains", "strict": True, "schema": schema}}
hills = "高い山を3つ、道具を使わずに挙げてください。"


def right(text):
    try:
        three = json.loads(text)["mountains"]
    except ValueError:
        return False
    kinds = [{k: type(v) for k, v in m.items()} for m in three]
    return len(three) == 3 and kinds == [{"name": str, "metres": int, "country": str, "volcano": bool}] * 3


for name, more in {
    "a schema": {},
    "a schema, by chance": {"temperature": 1, "seed": 3},
    "a schema, after thinking": {"reasoning_effort": "medium"},
    "a schema, with tools at hand": {"tools": tools},
}.items():
    thought, made, reason, usage, *_ = read(
        ask(hills, response_format=form, stream=True, stream_options={"include_usage": True}, **more)
    )
    called = "tools" in more and reason == "tool_calls"  # gpt-oss sometimes does, though asked not to
    check(
        name,
        called or (reason == "stop" and right(made)),
        (reason, usage.completion_tokens, made, thought[:30]),
    )
asked = ask("What will the weather be in Oslo tomorrow?", response_format=form, tools=tools).choices[0]
check("a call where a form is wanted", asked.finish_reason == "tool_calls", asked.message)
made = (
    ask("Say hello, in plain words, without any JSON.", response_format=form, **brief)
    .choices[0]
    .message.content
)
check("a schema that does not suit the question", right(made), made)
long = {"messages": "Count from 1 to 300, with a line for each.", "max_tokens": 200}
speeds = []
for more in ({}, {"response_format": {"type": "json_object"}}):
    start = time.time()
    count = ask(**long, **more).usage.completion_tokens
    speeds.append((time.time() - start) * 1e3 / count)
check("a form takes little time", speeds[1] < speeds[0] + 3, "%.1f and %.1f ms a token" % tuple(speeds))

leaving = ask("Write a very long story about the sea.", stream=True)
for i, _ in enumerate(leaving):
    if i == 10:
        break
leaving.close()


def next_one(name):
    start = time.time()
    ask("Hi", max_tokens=1)
    check(name, time.time() - start < 3, f"{time.time() - start:.2f} s until the next")


# two answers take turns: a short question does not wait for a long answer, which stays what it was
long = "Write a long story about a lighthouse keeper."
ask(long, max_tokens=1, **brief)  # so that both find the same tokens in memory
once = ask(long, max_tokens=700, **brief).choices[0].message
results.clear()
beside = threading.Thread(
    target=lambda: results.append(ask(long, max_tokens=700, **brief).choices[0].message)
)
beside.start()
time.sleep(1)
start = time.time()
short = ask("What is 8 plus 1? Only the number.", max_tokens=300, **brief).choices[0].message.content
check(
    "a short question beside a long answer",
    "9" in short and beside.is_alive(),
    f"{time.time() - start:.1f} s",
)
beside.join()
same = len(commonprefix([once.content or "", results[0].content or ""]))
check(
    "and the long answer stays the same", once.content == results[0].content, f"{same} letters are the same"
)

next_one("a client that leaves a stream stops its answer")
try:
    ask("Write a very long story about the sea.", timeout=1.5)
except openai.APITimeoutError:
    next_one("a client that leaves before its answer is whole")
else:
    check("a client that leaves before its answer is whole", False, "the answer came too soon")

refused(
    "an image",
    400,
    messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}],
)
refused("an unknown tool", 400, tools=tools, tool_choice={"type": "function", "function": {"name": "g"}})
refused("an unknown form", 400, response_format={"type": "xml"})
limits = {"type": "string", "pattern": "^[A-Z][a-z]{2,9}-[0-9]{3}$"}
schema = {
    "type": "object",
    "properties": {"code": limits, "rating": {"type": "integer", "minimum": 7, "maximum": 9}},
}
schema |= {"required": ["code", "rating"], "additionalProperties": False}
form = {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}
text = ask("Rate the film Alien from 1 to 5.", response_format=form, max_tokens=2000, **brief)
text = text.choices[0].message.content
made = json.loads(text)
ok = re.search(limits["pattern"], made["code"]) and 7 <= made["rating"] <= 9
check("a pattern and a range", ok, text)
broken = {"name": "x", "schema": {"type": "string", "pattern": "a(?=b)"}}
refused(
    "a schema with something unknown", 400, response_format={"type": "json_schema", "json_schema": broken}
)
never = {"type": "object", "properties": {"a": {"enum": []}}, "required": ["a"]}
together = [
    threading.Thread(target=lambda: results.append(ask("What is 8 plus 1? Only the number."))),
    threading.Thread(
        target=refused,
        args=("a schema that nothing fits", 400),
        kwargs={"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": never}}},
    ),
]
results.clear()
[t.start() for t in together]
[t.join() for t in together]
check("and the question beside it is answered", results and "9" in results[0].choices[0].message.content)
refused("too long", 400, messages="word " * 40000)
refused("a wrong temperature", 400, temperature=9)
refused("no messages", 400, messages=[])


def raw(method, path, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c.request(
        method,
        path,
        body,
        {"Authorization": f"Bearer {key}", **{k.replace("_", "-"): v for k, v in headers.items()}},
    )
    r = c.getresponse()
    return r.status, r.read().decode()


def other(path, **body):
    """Through another API than OpenAI's older one."""
    status, said = raw("POST", path, json.dumps({"model": model} | body), Content_Type="application/json")
    return status, json.loads(said)


hill = "日本で一番高い山は何ですか？一言で答えてください。"
status, said = other("/v1/messages", max_tokens=3000, messages=[{"role": "user", "content": hill}])
text = "".join(b.get("text", "") for b in said.get("content", []))
check("Anthropic's API", status == 200 and "富士" in text and said["stop_reason"] == "end_turn", text or said)
weather = tools[0]["function"]
described = {"name": "weather", "description": weather["description"], "input_schema": weather["parameters"]}
status, said = other(
    "/v1/messages",
    max_tokens=3000,
    messages=[{"role": "user", "content": "What is the weather in Oslo today?"}],
    tools=[described],
    tool_choice={"type": "any"},
)
calls = [b for b in said.get("content", []) if b["type"] == "tool_use"]
check("a call in it", calls and "Oslo" in calls[0]["input"].get("city", ""), calls or said)
status, said = other("/v1/responses", input=hill)
text = "".join(c["text"] for o in said.get("output", []) if o["type"] == "message" for c in o["content"])
check("OpenAI's newer API", status == 200 and "富士" in text and said["status"] == "completed", text or said)
status, said = other(
    "/v1/responses",
    input="What is the weather in Oslo today?",
    tools=[{"type": "function"} | weather],
    tool_choice="required",
)
calls = [o for o in said.get("output", []) if o["type"] == "function_call"]
check("a call in that", calls and "Oslo" in calls[0]["arguments"], calls or said)
stats = json.loads(raw("GET", "/stats")[1])
check("what the engine has done", "answers" in json.dumps(stats), stats)

asked = json.dumps({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1})
check(
    "a web page's plain text is refused",
    raw("POST", "/v1/chat/completions", asked, Content_Type="text/plain")[0] == 415,
)
check("broken JSON", raw("POST", "/v1/chat/completions", "{", Content_Type="application/json")[0] == 400)
check("an unknown address", raw("GET", "/v1/nothing")[0] == 404)
check("health", raw("GET", "/health")[0] == 200)
if key != "none":
    check("a wrong key", raw("GET", "/v1/models", Authorization="Bearer wrong")[0] == 401)
print("FAIL" if failed else "OK")
sys.exit(bool(failed))
