"""Checks the server that starts and stops the engine: changing the model, stopping when idle, and recovering from what can go wrong.

Usage: pixi run test-serving                      with an engine that only pretends (pretend_engine.py): needs no GPU, 1 minute
       pixi run test-serving MODEL_A MODEL_B      with two prepared models: 3 to 5 minutes, since the engine starts ten times
"""

import http.client
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from tests.server import common
from tests.server.pretend_engine import as_installed, pretend_root

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "data/cargo/release/skiff"
REAL = len(sys.argv) > 2
A, B = sys.argv[1:3] if REAL else ("model-a", "model-b")
PORT, KEY, IDLE = common.free_port(), "test-key", 8 if REAL else 3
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
    """The process numbers of those that our server has started."""
    return common.engines(server.pid)


def gone(pids):
    """Whether these engines have ended, also after their server."""
    return not any(common.is_alive(pid) for pid in pids)


def wait_for(what, seconds):
    end = time.time() + seconds
    while time.time() < end and not what():
        time.sleep(0.1)
    return what()


def vram():
    ask_for = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(ask_for, capture_output=True, text=True).stdout)


def start(*settings, key=KEY, cli=CLI):
    env = os.environ | {"ENGINE_API_KEY": key}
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


def later(seconds, job):
    time.sleep(seconds)
    return job()


def unit_of(engine):
    """Its name ends with the number of the `skiff engine` that has started it."""
    return Path(f"/proc/{engine}/cgroup").read_text().strip().rsplit("/", 1)[1]


def left_behind(units):
    """Those of them that systemd still knows, such as ones that have failed."""
    ask_for = ["systemctl", "--user", "list-units", "--all", "--plain", "--no-legend", *units]
    return subprocess.run(ask_for, capture_output=True, text=True).stdout


def family(pid):
    """This process and all that it has started."""
    children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    return [pid] + [p for child in children for p in family(int(child))]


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
pretended = Path(temporary.name, "data/prepared")
if REAL and subprocess.run(["pgrep", "-x", "llm"], capture_output=True).returncode == 0:
    sys.exit(
        "an engine is running already, perhaps the one of your chat: there is no room on the GPU for another one"
    )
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

    if not REAL:  # what can be known while the lock is not free
        now, other = (A, B) if A in running() else (B, A)

        def look():
            return call("GET", "/health")[1], call("GET", "/stats")[1]["running"]

        seen = together(
            lambda: ask(now, "Count from 1 to 60."),
            lambda: later(0.3, lambda: ask(other)),
            lambda: later(0.7, look),
            lambda: later(2.0, look),
        )
        (health, stats), (health_then, stats_then) = seen[2:]
        right = (
            health["running"] == now and health.get("starting") is None and stats and stats["model"] == now
        )
        check("it is running, though another question waits for its end", right, seen[2])
        right = health_then["running"] is None and health_then.get("starting") == other and stats_then is None
        check("then the other one is starting", right, seen[3])
        ask(other, "Have a slow end.")
        c = send("POST", "/unload")
        time.sleep(0.5)
        check("while it stops, nothing is running", look() == ({**health, "running": None}, None), look())
        c.sock.close()
        t = time.time()
        right = "東京" in str(ask(now)) and time.time() - t > 3  # two seconds to stop, and then the start
        check("its end is waited for, though who asked for it has left", right, f"{time.time() - t:.1f} s")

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
        t = time.time()
        status, a = ask(now, "Please mumble.")
        check("a line that cannot be read is a failure", status == 500 and "cannot be read" in str(a), a)
        check("and the engine goes on", "東京" in str(ask(now)) and time.time() - t < 5, running())
        check("a line that is no UTF-8 does not matter", "東京" in str(ask(now, "Print rubbish.")))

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
    last = engines()
    if REAL:
        server.send_signal(signal.SIGTERM)
    else:
        now, other = (A, B) if A in running() else (B, A)
        said.clear()
        t = time.time()
        answer, (refused, then), _ = together(
            lambda: ask(now, "Count from 1 to 60."),
            lambda: later(0.3, lambda: (ask(other), time.time() - t)),
            lambda: later(0.6, lambda: server.send_signal(signal.SIGTERM)),
        )
        check("the server is told to end: an answer may end", "59" in answer, answer)
        check("who still waits is refused at once", refused[0] == 503 and then < 1, (refused, then))
        check("and no engine starts for that", not any("starting" in s for s in said), said)
    server.wait(20)
    check("the server ends, and the engine with it", last and wait_for(lambda: gone(last), 5), last)
    if not REAL:
        said.clear()
        server = start()
        ask(A, "Have a slow end.")
        refused, _ = together(lambda: ask(B), lambda: later(0.7, lambda: server.send_signal(signal.SIGTERM)))
        server.wait(20)
        right = refused[0] == 503 and not any(f"starting {B}" in s for s in said)
        check(
            "told to end while an engine stops for another one: that one does not start",
            right,
            (refused, said),
        )

    said.clear()
    server = start()
    ask(now)
    last = engines()
    server.kill()
    server.wait()
    check("the server is killed: the engine ends too", last and wait_for(lambda: gone(last), 15), last)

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
    server.terminate()
    server.wait(20)

    if not REAL:  # what people should know of a model
        file, about = Path(temporary.name, f"models/{B}.gguf"), pretended / A / "pretend/ready.json"
        before = about.read_text()
        about.write_text(
            json.dumps(json.loads(before) | {"ram": 9999, "sources": {"model": {"gone.mojo": ""}}})
        )
        file.write_text("broken")
        said.clear()
        server = start()
        check("nothing runs, so nothing is old", call("GET", "/health")[1]["prepared_with_older_files"] == [])
        for _ in range(2):
            ask(A, logit_bias={"7": 12345})
        old = call("GET", "/health")[1]["prepared_with_older_files"]
        check("prepared with older files", old == ["model"], old)
        text = "".join(said)
        check("it is said that the PC has too little RAM", "this model needs about 9999" in text, text)
        check(
            "and once what is ignored, without its value",
            text.count("logit_bias") == 1 and "12345" not in text,
            text,
        )
        first, again = ask(B), ask(B)
        check("an engine that cannot start", first[0] == 503 and "model is broken" in str(first), first)
        right = again[0] == 503 and "model is broken" in str(again) and "next try" in str(again)
        check("is not started again at once", right and "".join(said).count(f"starting {B}") == 1, again)
        ask(A)
        last = engines()
        ask(B)
        check("and keeps no other from running", running() == A and engines() == last, running())
        other = about.parents[2] / "model-c"  # a second one that cannot start
        shutil.copytree(about.parents[1], other)
        third = file.with_name("model-c.gguf")
        third.write_text("broken")
        both = [threading.Thread(target=ask, args=("model-c",)) for _ in range(2)]  # one waits for the other
        for one in both:
            one.start()
        for one in both:
            one.join()
        for model in (B, "model-c", B):
            ask(model)
        starts = ["".join(said).count(f"starting {model}") for model in ("model-c", B)]
        check("nor is one of two such models, asked in turn", starts == [1, 1], starts)
        third.unlink()
        shutil.rmtree(other)
        about.write_text(before)
        file.write_text("")
        server.terminate()
        server.wait(20)

    # The engine in its unit, as systemd runs it
    has_systemd = subprocess.run(["systemd-run", "--user", "--wait", "--quiet", "true"], capture_output=True)
    if REAL or has_systemd.returncode:
        print("left out: an engine that only pretends, in a unit of systemd")
    else:
        del pretending["ENGINE_CMD"]
        pretending |= as_installed(temporary.name)
        units = []

        def ask_in_unit(text="日本の首都は？一言で。", model=A):
            """Starts the engine first, to note its unit."""
            ask(model)
            units.extend(unit_of(engine) for engine in engines())
            return ask(model, text)

        # a program that has run the compiler itself must still hear signals
        for sign in signal.SIGTERM, signal.SIGINT:
            Path(temporary.name, "data/bin/llm.sources").unlink(missing_ok=True)
            command = [CLI, "say", A, "Write a very long story.", "--port", str(PORT)]
            p = subprocess.Popen(
                command, env=os.environ | pretending, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
            )
            there = wait_for(lambda p=p: common.engines(p.pid), 10)
            time.sleep(2)
            last = common.engines(p.pid)
            p.send_signal(sign)
            heard = wait_for(lambda p=p: p.poll() is not None, 3)
            check(f"{sign.name} after compiling", there and heard and p.returncode == -sign, p.returncode)
            if not heard:
                p.kill()
            check("and its engine ends", last and wait_for(lambda: gone(last), 5), p.stdout.read().decode())

        copy = Path(temporary.name, "skiff")
        shutil.copy(CLI, copy)
        said.clear()
        server = start(cli=copy)
        check("an engine in its unit", "東京" in str(ask_in_unit()) and units, units)
        call("POST", "/unload")
        check("leaves nothing behind", not left_behind(units), left_behind(units))
        shutil.copy(CLI, copy.with_suffix(".new"))
        os.replace(copy.with_suffix(".new"), copy)
        check("skiff was compiled again: the old one still starts engines", "東京" in str(ask_in_unit()))

        answer = ask_in_unit("Please crash.")
        check("an engine that crashes: the client hears why", "signal 11" in str(answer), answer)
        answer = ask_in_unit("Take all RAM.")
        check("one that takes too much RAM", answer[0] == 502 and "the 1 GB of RAM" in str(answer), answer)
        check(
            "neither leaves something behind", wait_for(lambda: not left_behind(units), 3), left_behind(units)
        )

        ask_in_unit("Have a slow end.")
        last, saved = engines(), Path(temporary.name, "data/saved")
        saved.unlink()
        for pid in family(server.pid):  # as `systemctl stop` does
            os.kill(pid, signal.SIGTERM)
        server.wait(20)
        check("all are told to end: the engine saves first", gone(last) and saved.exists(), said[-3:])

        said.clear()
        server = start()
        ask_in_unit()
        last = engines()
        server.kill()
        server.wait()
        check("the server is killed: the unit ends", last and wait_for(lambda: gone(last), 10), last)
        check("and nothing is left", wait_for(lambda: not left_behind(units), 3), left_behind(units))

    if not REAL:  # models that are there, but cannot start
        files = Path(temporary.name) / "models"
        family, kind = b"general.architecture", b"gemma4"
        head = b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
        head += struct.pack("<Q", len(family)) + family + struct.pack("<IQ", 8, len(kind)) + kind
        for name in (A, B, "not-prepared", f"{A}-never-prepared"):
            (files / f"{name}.gguf").write_bytes(head)
        (files / "no-model.gguf").write_bytes(b"GGUF")
        ready = pretended / A / "pretend/ready.json"
        ready.write_text(
            ready.read_text().replace('"tools": ""', '"tools": "max = another"')
        )  # as after an update
        said.clear()
        server = start()
        names = [m["id"] for m in call("GET", "/v1/models")[1]["data"]]
        check("one of another version is not in the list", names == [B], names)
        check("the server says so when it starts", any(f"pixi run prepare {A})" in s for s in said), said)
        for name, why in (
            (A, f"pixi run prepare {A}"),
            (A[1:], f"pixi run prepare {A}"),  # fits another one too, which was never prepared
            ("not-prep", "pixi run prepare not-prepared"),
            ("no-model", "cannot be used"),
        ):
            status, a = call("POST", "/v1/chat/completions", question(name))
            check(f"{name}: why it cannot start", status == 400 and why in a["error"]["message"], (status, a))
        status, a = call("POST", "/v1/messages", json.dumps(theirs | {"model": A}))
        check("the same in /v1/messages", status == 400 and A in a["error"]["message"], a)
        check("an unknown one", call("POST", "/v1/chat/completions", question("nothing"))[0] == 404)
        check("nothing has started for these, either", not engines())
        ready = pretended / B / "pretend/ready.json"
        about = ready.read_text()
        ready.write_text(
            json.dumps(json.loads(about) | {"header": "0"})
        )  # as if it came from another file of this name
        status, a = call("POST", "/v1/chat/completions", question(B))
        seen = (status, a, call("GET", "/v1/models")[1]["data"])
        right = status == 400 and "another one than" in str(a) and not seen[2] and not engines()
        check("one whose file was replaced is not prepared during a question", right, seen)
        ready.write_text(about)
        (pretended / B / "pretend/measured.json").unlink()
        server.terminate()
        server.wait(20)
        said.clear()
        server = start()
        wait_for(lambda: len(said) > 3, 2)
        check("a server without any model says so", "none that can start" in "".join(said), said)
        server.terminate()
        server.wait(20)
        said.clear()
        server = start("--length", "32k")
        check(
            "a wrong setting is said at once",
            server.wait(10) == 1 and "--length needs" in "".join(said),
            said,
        )
finally:
    if server.poll() is None:
        server.terminate()
    if failed:
        print("".join(said[-60:]))
print(f"{failed} failed")
sys.exit(bool(failed))
