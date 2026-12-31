"""Checks the server that starts and stops the engine: changing the model, stopping when idle, and recovering from what can go wrong.

Usage: pixi run test-serving                      with an engine that only pretends (pretend_engine.py): needs no GPU, 1 minute
       pixi run test-serving MODEL_A MODEL_B      with two prepared models: 3 to 5 minutes, since the engine starts ten times
"""

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from tests.server.pretend_engine import pretend_root

ROOT = Path(__file__).resolve().parents[2]
REAL = len(sys.argv) > 2
A, B = sys.argv[1:3] if REAL else ("model-a", "model-b")
PORT, KEY, IDLE = 8097, "test-key", 8 if REAL else 3
failed, said = 0, []


def check(name, ok, seen=""):
    global failed
    failed += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {name}   {str(seen)[:200]}", flush=True)


def send(method, path, body=None, key=KEY, kind="application/json", **more):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    c.request(method, path, body, {"Authorization": f"Bearer {key}", "Content-Type": kind} | more)
    return c


def call(method, path, body=None, **more):
    r = send(method, path, body, **more).getresponse()
    return r.status, json.loads(r.read())


def question(model, text="日本の首都は？一言で。", **more):
    messages = [{"role": "user", "content": text}]
    more = {"max_tokens": 400, "temperature": 0, "reasoning_effort": "low"} | more
    return json.dumps({"model": model, "messages": messages, **more})


def ask(model, text="日本の首都は？一言で。", **more):
    status, a = call("POST", "/v1/chat/completions", question(model, text, **more))
    return a["choices"][0]["message"]["content"] if status == 200 else (status, a)


def running():
    return call("GET", "/health")[1]["running"]


def engines():
    """The process numbers of all that run."""
    pattern = "data/bin/llm /" if REAL else f"pretend_engine.py engine {temporary.name}"
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout
    name = "llm" if REAL else "python"
    return [int(p) for p in out.split() if comm(p).startswith(name)]


def comm(pid):
    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        return ""  # it has just ended


def wait_for(what, seconds):
    end = time.time() + seconds
    while time.time() < end and not what():
        time.sleep(0.1)
    return what()


def vram():
    ask_for = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(ask_for, capture_output=True, text=True).stdout)


def start(*settings, key=KEY):
    env = os.environ | {"ENGINE_API_KEY": key}
    cli = ROOT / "data/cargo/release/llm-cli"
    command = [cli, "serve", "--port", str(PORT), "--idle", str(IDLE / 60)]
    command += ["--disk", str(ROOT / "data/tests/conversations")]  # not among the user's own
    command += settings
    if not REAL:
        env |= pretending
        command += ["--think-limit", "10"]
    p = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    threading.Thread(target=lambda: said.extend(p.stdout), daemon=True).start()
    wait_for(lambda: p.poll() is not None or any("ready at" in s for s in said), 120)
    return p


def own_address():
    """This PC's address in its network, which a container calls."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("192.0.2.1", 9))  # this sends nothing
        return s.getsockname()[0]


def speaks(address, source):
    """Whether the server speaks with somebody who calls this address from that one."""
    try:
        c = http.client.HTTPConnection(address, PORT, timeout=5, source_address=(source, 0))
        c.request("GET", "/health")
        return c.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False


def together(*jobs):
    """Runs all at the same time. Their results."""
    out = [None] * len(jobs)

    def run(i):
        try:
            out[i] = jobs[i]()
        except Exception as problem:
            out[i] = problem

    threads = [threading.Thread(target=run, args=[i]) for i in range(len(jobs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


before = vram() if REAL else 0
temporary = tempfile.TemporaryDirectory()
pretending = {} if REAL else pretend_root(temporary.name, (A, B))
assert not engines(), "an engine is running already"
server = start()
try:
    # The door
    status, models = call("GET", "/v1/models")
    check("models", status == 200 and len(models["data"]) >= 2, [m["id"] for m in models["data"]])
    check("wrong key", call("GET", "/v1/models", key="wrong")[0] == 401)
    check("unknown model", call("POST", "/v1/chat/completions", question("nothing"))[0] == 404)
    check("no JSON", call("POST", "/v1/chat/completions", "{")[0] == 400)
    check("another type", call("POST", "/v1/chat/completions", "{}", kind="text/plain")[0] == 415)
    check("too large", call("POST", "/v1/chat/completions", " " * (9 << 20))[0] == 413)
    check("nothing has started for these", not engines() and running() is None)

    # Starting and changing
    t = time.time()
    check(f"first question for {A}", "東京" in str(ask(A)), f"{time.time() - t:.1f} s")
    t = time.time()
    check("second one", "東京" in str(ask(A)), f"{time.time() - t:.1f} s")
    t = time.time()
    check(f"first question for {B}", "東京" in str(ask(B)), f"{time.time() - t:.1f} s")
    check("only one engine", len(engines()) == 1 and B in running(), running())
    answers = together(*[lambda m=m: ask(m) for m in (A, B, A, B, A)])
    check("five questions at once for two models", all("東京" in str(a) for a in answers), answers)
    changes = sum("starting" in s for s in said[-200:])
    check("without changing back and forth", changes <= 6, f"{changes} starts in all")

    page = call("POST", "/unload", Origin="https://example.com")[0]
    check("a web page from elsewhere cannot stop it", page == 403 and running(), page)
    check("one from this PC may ask", call("GET", "/v1/models", Origin="http://localhost:3000")[0] == 200)

    # A stream, during which another model is asked for
    now, other = (A, B) if A in running() else (B, A)

    def stream():
        r = send(
            "POST", "/v1/chat/completions", question(now, "Count from 1 to 60.", stream=True)
        ).getresponse()
        parts, first = [], None
        for line in r:
            if line.startswith(b"data: "):
                first = first or time.time()
                parts.append(line)
        return len(parts), parts[-1], time.time() - first

    (parts, last, took), answer = together(stream, lambda: (time.sleep(1), ask(other))[1])
    check("a stream is not cut off by a change", last == b"data: [DONE]\n" and took > 0.3, f"{parts} parts")
    check("and the change comes after it", "東京" in str(answer), answer)

    if not REAL:
        r = send("POST", "/v1/chat/completions", question(now, "Please fail.", stream=True)).getresponse()
        text = r.read().decode()
        check("a stream that breaks off says so", '"error"' in text and "[DONE]" not in text, text)

    if not REAL:

        def thoughts(**more):
            answer = call("POST", "/v1/chat/completions", question(now, "Please think.", **more))[1]
            return answer["choices"][0]["message"]["reasoning_content"].count("hm")

        many = thoughts(), thoughts(thinking_token_budget=3), thoughts(thinking_budget_tokens=15)
        check("a limit for thoughts, the server's or the question's", many == (10, 3, 15), many)

    # The other two APIs, and what the server says of itself
    talk = [{"role": "user", "content": "日本の首都は？一言で。"}]
    new = {"model": now, "input": talk, "max_output_tokens": 400, "reasoning": {"effort": "low"}}
    status, a = call("POST", "/v1/responses", json.dumps(new))
    said_there = [
        part["text"] for item in a.get("output", []) if item["type"] == "message" for part in item["content"]
    ]
    check("/v1/responses", status == 200 and a["status"] == "completed" and "東京" in str(said_there), a)
    theirs = {"model": now, "messages": talk, "max_tokens": 400}
    status, a = call("POST", "/v1/messages", json.dumps(theirs), key="", **{"x-api-key": KEY})
    check("/v1/messages", status == 200 and a["stop_reason"] == "end_turn" and "東京" in str(a["content"]), a)
    status, a = call("POST", "/v1/messages", json.dumps(theirs), key="", **{"x-api-key": "wrong"})
    check("with the wrong key", status == 401 and a["error"]["type"] == "authentication_error", a)

    def events(path, body):
        """What a stream's events say they are."""
        r = send("POST", path, json.dumps(body | {"stream": True})).getresponse()
        return [json.loads(line[6:])["type"] for line in r if line.startswith(b"data: ")]

    kinds = events("/v1/responses", new)
    whole = kinds[0] == "response.created" and kinds[-1] == "response.completed"
    check("a stream of /v1/responses", whole and "response.output_text.delta" in kinds, kinds)
    kinds = events("/v1/messages", theirs)
    whole = kinds[0] == "message_start" and kinds[-2:] == ["message_delta", "message_stop"]
    check("a stream of /v1/messages", whole and "content_block_delta" in kinds, kinds)
    if not REAL:
        kinds = events("/v1/messages", theirs | {"messages": [{"role": "user", "content": "Please fail."}]})
        check("one that breaks off says so", kinds[-1] == "error", kinds)
    stats = call("GET", "/stats")[1]["running"]
    check("/stats", stats["model"] == now and stats["since_start"]["answers"] >= 4, stats)

    # Clients that leave
    c = send("POST", "/v1/chat/completions", question(now))
    time.sleep(1.0)
    c.sock.close()
    check("a client leaves while its model starts", "東京" in str(ask(now)), running())
    c = send("POST", "/v1/chat/completions", question(now, "Write a very long story.", max_tokens=6000))
    time.sleep(2)
    c.sock.close()
    t = time.time()
    check("a client leaves during its answer", "東京" in str(ask(now)), f"{time.time() - t:.1f} s")

    # An engine that dies
    os.kill(engines()[0], signal.SIGKILL)
    check("the engine is killed", wait_for(lambda: running() is None, 5))
    check("the next question starts it again", "東京" in str(ask(now)), running())
    cut, _ = together(
        lambda: ask(now, "Write a very long story.", max_tokens=6000),
        lambda: (time.sleep(2), os.kill(engines()[0], signal.SIGKILL)),
    )
    check("killed during an answer: the client hears of it", not isinstance(cut, str), cut)
    answer = ask(now)
    check("and the next question is answered", "東京" in str(answer), answer)

    # Stopping
    check("/unload", call("POST", "/unload")[0] == 200 and not engines() and running() is None)
    if REAL:
        check("the VRAM is free", wait_for(lambda: vram() < before + 100, 3), f"{before} -> {vram()} MiB")
    ask(now)
    t = time.time()
    check("it stays for a while", not wait_for(lambda: not engines(), IDLE - 2))
    check("and stops when nobody asks", wait_for(lambda: not engines(), 10), f"{time.time() - t:.1f} s")
    if REAL:  # what the engine puts on the SSD when it stops
        notes = f"Notes of {time.time()}. " + "".join(
            f"Bird {i} sings at {i % 24} o'clock. " for i in range(200)
        )
        talk = [{"role": "user", "content": notes + "Say OK."}]
        first = call("POST", "/v1/chat/completions", question(now, messages=talk))[1]
        call("POST", "/unload")
        talk += [{"role": "assistant", "content": first["choices"][0]["message"]["content"]}]
        talk += [{"role": "user", "content": "At what time does bird 5 sing? Only the number."}]
        again = call("POST", "/v1/chat/completions", question(now, messages=talk))[1]
        read, known = (
            again["usage"]["prompt_tokens"],
            again["usage"]["prompt_tokens_details"]["cached_tokens"],
        )
        text = again["choices"][0]["message"]["content"]
        check(
            "a conversation goes on after the engine was stopped",
            known > 0.9 * read and "5" in text,
            f"{known} of {read}",
        )
    ask(now)
    server.send_signal(signal.SIGTERM)
    server.wait(20)
    check("the server ends, and the engine with it", wait_for(lambda: not engines(), 5))

    said.clear()
    server = start()
    ask(now)
    server.kill()
    server.wait()
    check("the server is killed: the engine ends too", wait_for(lambda: not engines(), 15))

    pc = own_address()
    said.clear()
    server = start()
    check("only 127.0.0.1 answers", speaks("127.0.0.1", "127.0.0.1") and not speaks(pc, pc))
    server.terminate()
    server.wait(20)
    said.clear()
    server = start("--containers", "on", key="")
    check(
        "for containers there must be a key", server.wait(10) == 1 and "ENGINE_API_KEY" in "".join(said), said
    )
    said.clear()
    server = start("--containers", "on")
    check("with --containers the PC's own address, too", speaks("127.0.0.1", "127.0.0.1") and speaks(pc, pc))
    check("but not for a caller with another one", not speaks(pc, "127.0.0.1"))
finally:
    if server.poll() is None:
        server.terminate()
    if failed:
        print("".join(said[-60:]))
print(f"{failed} failed")
sys.exit(bool(failed))
