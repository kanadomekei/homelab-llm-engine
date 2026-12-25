"""Asks a running engine/server.py through OpenAI's own Python library, as other programs would. Outside the MAX container.

Usage: SERVE=8090 ... ./run.sh engine/server.py MODEL    and then    uvx --with openai python tests/server.py [port] [key]
"""

import http.client
import json
import sys
import threading
import time

import openai

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8090
key = sys.argv[2] if len(sys.argv) > 2 else "none"
client = openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key=key, max_retries=0, timeout=120)
model = client.models.list().data[0].id
failed = 0


def check(name, ok, seen=""):
    global failed
    failed += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {name}   {str(seen)[:160]!r}", flush=True)


def ask(messages, **more):
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    return client.chat.completions.create(model=model, messages=messages, **more)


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
story = "Invent a name for a cat. Answer with the name only."
names = [
    ask(story, temperature=1, seed=s, max_tokens=600).choices[0].message.content for s in (4, 1, 1, 2, 3)
]
check("chance, and the same seed", len(set(names)) > 1 and names[1] == names[2], names)
check("top_p", bool(ask(story, temperature=1, top_p=0.9).choices[0].message.content))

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

leaving = ask("Write a very long story about the sea.", stream=True)
for i, _ in enumerate(leaving):
    if i == 10:
        break
leaving.close()
start = time.time()
ask("Hi", max_tokens=1)
check(
    "a client that leaves stops its answer",
    time.time() - start < 3,
    f"{time.time() - start:.2f} s until the next",
)

refused(
    "an image",
    400,
    messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}],
)
refused("tools", 400, tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}])
refused("too long", 400, messages="word " * 6000)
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
