"""Uses the server for hours, as many programs at once would, badly behaved ones among them. Are the answers still right, and the memory and
the speed still the same at the end?

It gives way to other programs: when the PC runs short of RAM the engine is stopped and everybody waits, and a model that does not fit now
is left out until its next turn.

Usage: pixi run test-hours [HOURS] [MODEL...]    (2 hours; without names, all prepared models. It starts a server of its own, and
writes what it sees every minute to data/tests/endurance.csv)
"""

import csv
import http.client
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOURS = float(sys.argv[1]) if len(sys.argv) > 1 else 2
PORT, KEY = 8098, "test-key"
IDLE = 1.0  # minutes
CHANGE = 600  # seconds with one model
SHORT, SPARE = (
    5000,
    6000,
)  # MiB: with less free RAM the engine is stopped; so much must be left beside a model that is to be started
counts, problems, speeds = {}, [], {}
lock = threading.Lock()


def send(body, path="/v1/chat/completions"):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    text = body if isinstance(body, str) else json.dumps(body)
    c.request("POST", path, text, {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    return c


def ask(model, messages, **more):
    """(status, message, tokens of the prompt, of these reused, tokens written)"""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    c = send({"model": model, "messages": messages, "temperature": 0, "reasoning_effort": "low", **more})
    r = c.getresponse()
    a = json.loads(r.read())
    c.close()
    if r.status != 200:
        return r.status, a, 0, 0, 0
    u = a["usage"]
    reused = u["prompt_tokens_details"]["cached_tokens"]
    return 200, a["choices"][0]["message"], u["prompt_tokens"], reused, u["completion_tokens"]


# What a client does. Each returns None, or what was wrong


def sum_of_two(model, r):
    a, b = r.randrange(100, 1000), r.randrange(100, 1000)
    status, m, *_ = ask(model, f"What is {a} + {b}? Only the number.", max_tokens=1500)
    if status != 200 or str(a + b) not in (m["content"] or "").replace(",", ""):
        return f"{a} + {b}: {status} {m}"


def talk(model, r):
    """A conversation that grows; at its end the model must still know its beginning."""
    word = r.choice(["Walnut", "Lantern", "Harbor", "Saffron", "Glacier"]) + str(r.randrange(100, 1000))
    messages = [{"role": "user", "content": f"My boat is called {word}. Say OK."}]
    for i in range(r.randrange(2, 6)):
        status, m, _, reused, _ = ask(model, messages, max_tokens=1500)
        if status != 200:
            return f"turn {i}: {status} {m}"
        if i and not reused:
            with lock:
                counts["talk: nothing reused"] = counts.get("talk: nothing reused", 0) + 1
        messages.append({"role": "assistant", "content": m["content"] or ""})
        filler = f"Note {i}: " + "The harbour was quiet and the boats came home. " * r.randrange(5, 150)
        messages.append({"role": "user", "content": filler + "Say OK."})
    messages[-1]["content"] = "What is my boat called? Only the name."
    status, m, *_ = ask(model, messages, max_tokens=1500)
    if status != 200 or word.lower() not in (m["content"] or "").lower():
        return f"boat {word}: {status} {m}"


def long_text(model, r):
    n = r.randrange(200, 1500)
    text = " ".join(f"Line {i}: bird {r.randrange(10**6)}." for i in range(n))
    status, m, tokens, *_ = ask(model, f"{text}\n\nHow many birds? Guess.", max_tokens=30)
    if status != 200:
        return f"{n} lines, {tokens} tokens: {status} {m}"


def too_long(model, r):
    status, m, *_ = ask(model, "word " * 60000)
    if status != 400 or m["error"]["code"] != "context_length_exceeded":
        return f"{status} {m}"


def nonsense(model, r):
    body = r.choice(["{", "[]", '{"messages": 3}', json.dumps({"model": model}), "\u0000", '{"a":' * 5000])
    c = send(body)
    status = c.getresponse().status
    c.close()
    if status not in (400, 404):
        return f"{body[:40]!r}: {status}"


def leaves(model, r):
    body = {"model": model, "messages": [{"role": "user", "content": "Write a long story about rain."}]}
    c = send({**body, "stream": True, "max_tokens": 3000})
    if r.random() < 0.7:
        c.getresponse().read(r.randrange(100, 20000))
    c.sock.close() if c.sock else c.close()


def half_a_request(model, r):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=100)
    c.connect()
    c.sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 500\r\n")
    time.sleep(r.random() * 5)
    c.close()


def form(model, r):
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}, "people": {"type": "integer"}},
        "required": ["city", "people"],
        "additionalProperties": False,
    }
    wanted = {"type": "json_schema", "json_schema": {"name": "city", "schema": schema}}
    question = f"A city in {r.choice(['France', 'Japan', 'Brazil', 'Kenya'])} and how many live there."
    status, m, *_ = ask(
        model, question, response_format=wanted, max_tokens=1500, temperature=0.8, seed=r.randrange(1000)
    )
    try:
        assert status == 200 and json.loads(m["content"]).keys() == {"city", "people"}
    except (AssertionError, ValueError, TypeError):
        return f"{status} {m}"


def tool(model, r):
    parameters = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    tools = [
        {
            "type": "function",
            "function": {"name": "get_weather", "description": "The weather now", "parameters": parameters},
        }
    ]
    city = r.choice(["Paris", "Osaka", "Lima"])
    status, m, *_ = ask(
        model, f"How is the weather in {city}?", tools=tools, tool_choice="required", max_tokens=1500
    )
    try:
        assert city in json.loads(m["tool_calls"][0]["function"]["arguments"])["city"]
    except (AssertionError, ValueError, KeyError, TypeError):
        return f"{status} {m}"


JOBS = {
    sum_of_two: 4,
    talk: 4,
    long_text: 1,
    too_long: 1,
    nonsense: 1,
    leaves: 2,
    half_a_request: 1,
    form: 2,
    tool: 2,
}


def client(number, model_now, paused, end):
    r = random.Random(number)
    while time.time() < end:
        if paused.is_set():
            time.sleep(1)
            continue
        job = r.choices(list(JOBS), JOBS.values())[0]
        model = model_now()
        try:
            wrong = job(model, r)
        except Exception as e:
            wrong = f"{type(e).__name__}: {e}"
        with lock:
            counts[job.__name__] = counts.get(job.__name__, 0) + 1
            if wrong:
                problems.append((job.__name__, model, wrong))
                print(f"  {time.strftime('%H:%M:%S')} {job.__name__} with {model}: {wrong[:300]}", flush=True)
        time.sleep(r.random() * 3)


def memory(pid):
    """MiB of RAM that a process has for itself, and its open files."""
    try:
        status = Path(f"/proc/{pid}/status").read_text()
        own = int(status.split("RssAnon:")[1].split()[0]) / 1024
        return round(own, 1), len(os.listdir(f"/proc/{pid}/fd"))
    except (OSError, IndexError):
        return 0, 0


def engine():
    out = subprocess.run(["pgrep", "-x", "llm"], capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else 0


def free():
    """MiB of RAM that programs can still get."""
    return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) // 1024


def needs(model):
    """MiB of RAM that must be free before the model is started: its file, and some more."""
    out = subprocess.run(
        [ROOT / "data/cargo/release/server", "model-find", model],
        check=True,
        capture_output=True,
        text=True,
    )
    return os.path.getsize(out.stdout.strip()) // 2**20 + SPARE


def speed(model):
    """Milliseconds a written token takes, with nobody else asking."""
    t = time.time()
    _, _, _, _, n = ask(model, "Count from 1 to 50, separated by commas.", max_tokens=200)
    return round((time.time() - t) * 1000 / max(n, 1), 2)


def main():
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            str(ROOT / "server/Cargo.toml"),
        ],
        check=True,
    )
    log = open(ROOT / "data/tests/endurance.log", "w")
    server = subprocess.Popen(
        [ROOT / "data/cargo/release/server", "serve", "--port", str(PORT), "--idle", str(IDLE)],
        env=os.environ | {"ENGINE_API_KEY": KEY, "WATCH": "1"},
        stdout=log,
        stderr=log,
    )
    time.sleep(2)
    c = http.client.HTTPConnection("127.0.0.1", PORT)
    c.request("GET", "/v1/models", headers={"Authorization": "Bearer " + KEY})
    ready = [m["id"] for m in json.loads(c.getresponse().read())["data"]]
    models = [m for m in ready if not sys.argv[2:] or any(w.lower() in m.lower() for w in sys.argv[2:])]
    sizes = {m: needs(m) for m in models}
    begin = time.time()
    end = begin + HOURS * 3600
    paused = threading.Event()
    now = [None]  # the model everybody asks for

    def next_model():
        """The next one in turn that there is room for, with no engine running."""
        at = models.index(now[0]) + 1 if now[0] else 0
        while time.time() < end:
            for m in models[at:] + models[:at]:
                if free() > sizes[m]:
                    now[0] = m
                    return
                counts[f"no room for {m}"] = counts.get(f"no room for {m}", 0) + 1
            time.sleep(30)

    next_model()
    model_now = lambda: now[0]
    clients = [
        threading.Thread(target=client, args=(i, model_now, paused, end), daemon=True) for i in range(4)
    ]
    for t in clients:
        t.start()
    out = open(ROOT / "data/tests/endurance.csv", "w", newline="")
    table = csv.writer(out)
    table.writerow(
        [
            "minute",
            "model",
            "engine_pid",
            "engine_mib",
            "engine_files",
            "server_mib",
            "server_files",
            "asked",
            "wrong",
            "ms_a_token",
        ]
    )
    changed = time.time()
    try:
        while time.time() < end and server.poll() is None:
            minute = min(time.time() + 60, end)
            short = False
            while time.time() < minute and not short:
                time.sleep(1)
                short = free() < SHORT
            took = ""
            if short or time.time() - changed > CHANGE:
                paused.set()
                if short:  # another program needs the RAM
                    counts["made room"] = counts.get("made room", 0) + 1
                    send("", "/unload").getresponse().read()
                time.sleep(IDLE * 60 + 30)
                for _ in range(60):  # an answer may still have been going on when the pause began
                    if not engine():
                        break
                    time.sleep(2)
                else:
                    problems.append(("idle", "", "the engine did not stop"))
                next_model()
                changed = time.time()
                if changed < end:
                    ask(model_now(), "Say OK.", max_tokens=100)
                    took = speed(model_now())
                    speeds.setdefault(model_now(), []).append(took)
                paused.clear()
            pid = engine()
            row = [
                round((time.time() - begin) / 60),
                model_now()[:12],
                pid,
                *memory(pid),
                *memory(server.pid),
                sum(counts.values()),
                len(problems),
                took,
            ]
            table.writerow(row)
            out.flush()
            print(*row, flush=True)
        if server.poll() is not None:
            problems.append(("server", "", f"it has ended: {server.returncode}"))
        for t in clients:
            t.join(300)
    finally:
        server.terminate()
        server.wait(30)
    print("asked:", counts)
    print("ms a token, each time a model came back:", speeds)
    kinds = {}
    for job, *_ in problems:
        kinds[job] = kinds.get(job, 0) + 1
    print(f"{len(problems)} wrong: {kinds}")
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
