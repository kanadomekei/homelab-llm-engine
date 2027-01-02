#!/usr/bin/env python
"""Behaves like `skiff engine FILE`, but has no model: always the same answer, and a long one for long questions.

What the lines mean that come in and go out is said in engine/front/service.mojo.
"""

import json
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
LENGTH = 4096
# its prompt is a text again that has the messages in JSON
CHAT = {"style": "", "bos": "", "template": "{{ messages | tojson }}"}
CHAT["efforts"] = {"": {}, "none": {"low": 1}, "low": {"low": 1}, "medium": {}, "high": {}}


def pretend_root(folder, names):
    """A folder like this repository's, with dummy models for this engine. What the CLI must have in its environment to use them."""
    root = Path(folder)
    version = json.loads((REPOSITORY / "format/shared.json").read_text())["prepared"]
    (root / "models").mkdir()
    for name in names:
        (root / f"models/{name}.gguf").touch()
        folder = root / "data/prepared" / name / "pretend"
        folder.mkdir(parents=True)
        ready = {"version": version, "ram": 1, "fp8_kv": False, "sources": {}, "tools": ""}
        (folder / "ready.json").write_text(json.dumps(ready))
        (folder / "chat.json").write_text(json.dumps(CHAT))
        (folder / "measured.json").touch()
    (root / "models/not-prepared.gguf").touch()
    (root / "data/model_folder").write_text(f"{root}/models\n")
    return {"PIXI_PROJECT_ROOT": str(root), "ENGINE_CMD": __file__, "LLM_GPU": "pretend"}


def as_installed(folder):
    """The same, but the CLI compiles the engine and has systemd run it, as it does with the real one: only the compiler pretends, too. What it
    makes starts this file."""
    mojo = Path(folder) / "bin/mojo"
    mojo.parent.mkdir()
    llm = mojo.with_name("llm")
    llm.write_text(f'#!/bin/sh\nexec {sys.executable} {__file__} engine "$@"\n')
    mojo.write_text(f'#!/bin/sh\nfor new; do :; done\ncp {llm} "$new"\n')
    for program in mojo, llm:
        program.chmod(0o755)
    path = f"{mojo.parent}:{os.environ['PATH']}"
    return {
        "PIXI_PROJECT_ROOT": str(folder),
        "LLM_GPU": "pretend",
        "PATH": path,
        "MODULAR_HOME": "none",
        "MEM": "1",
    }


TOO_LONG = {"status": 400, "code": "context_length_exceeded", "message": "the question is too long"}


def say(*words):
    print(*words, flush=True)


def tell(number, kind, content):
    say(number, kind, json.dumps(content, ensure_ascii=False))


def listen():
    for line in sys.stdin:
        word, number, *body = line.rstrip("\n").split(" ", 2)
        if word == "ask":
            questions.put((number, json.loads(body[0])))
        else:
            (left if word == "leave" else enough).add(number)
    left.add("all")
    questions.put(None)


def answer(number, asked):
    messages = json.loads(asked["prompt"])
    text = messages[-1]["content"]
    if "too long" in text:
        return tell(number, "failed", TOO_LONG)
    if asked["least"] > 1 and len(messages) > 5:
        return tell(number, "failed", TOO_LONG)
    tell(number, "begin", {})
    if "mumble" in text:
        say(number, 'answer "only half')
        while not left & {number, "all"}:  # it has other things to do only when it is told that nobody waits
            time.sleep(0.02)
        return None
    if "rubbish" in text:
        for pipe in (sys.stdout, sys.stderr):
            pipe.buffer.write(b"\xff\xfe is no UTF-8\n")
            pipe.flush()
    if "crash" in text:
        os.kill(os.getpid(), signal.SIGSEGV)
    if "all RAM" in text:
        taken = []
        while True:
            taken.append(b"x" * (16 << 20))
    if "slow end" in text:
        slow.add(number)
    if "think" in text:
        for _ in range(min(20, asked["thought"] or 20)):
            time.sleep(0.02)
            tell(number, "thinking", "hm ")
    long = 300 if "story" in text else 60 if "Count" in text else 0
    written = 0
    while written < long and number not in enough:
        if left & {number, "all"}:
            return None
        time.sleep(0.02)
        tell(number, "answer", f"{written} ")
        written += 1
    if "fail" in text:
        return tell(number, "failed", {"status": 500, "code": "", "message": "the engine failed"})
    if not long:
        tell(number, "answer", "東京")
    numbers = {"prompt": 10 * len(messages), "reused": 0, "written": written + 1}
    numbers |= {"reading_ms": 12.3, "token_ms": 20.0, "experts": 100, "copied": 5}
    return tell(number, "end", {"complete": number not in enough} | numbers)


questions, left, enough, slow = queue.Queue(), set(), set(), set()
if __name__ == "__main__":
    assert sys.argv[1] == "engine"
    print("pretending with", sys.argv[2], file=sys.stderr, flush=True)
    if Path(sys.argv[2]).read_bytes() == b"broken":
        sys.exit("this model is broken")
    time.sleep(1.5)
    threading.Thread(target=listen, daemon=True).start()
    say("ready", json.dumps({"length": LENGTH}))
    while question := questions.get():
        answer(*question)
    if slow:
        time.sleep(3)
    if "--data" in sys.argv:  # the real one puts its conversations there
        time.sleep(0.5)
        Path(sys.argv[sys.argv.index("--data") + 1], "saved").touch()
