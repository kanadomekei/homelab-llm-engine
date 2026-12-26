#!/usr/bin/env python
"""Behaves like `llm-cli engine FILE`, but has no model: always the same answer, and a long one for long questions.

What the lines mean that come in and go out is said in engine/front/service.mojo.
"""

import json
import queue
import sys
import threading
import time


def say(line):
    print(line, flush=True)


def listen():
    for line in sys.stdin:
        word, number, *body = line.rstrip("\n").split(" ", 2)
        if word == "ask":
            questions.put((number, json.loads(body[0])))
        else:
            left.add(number)
    left.add("all")
    questions.put(None)


def answer(number, asked):
    text = asked["messages"][0]["content"]
    for i in range(300 if "story" in text else 60 if "Count" in text else 1):
        if left & {number, "all"}:
            return
        time.sleep(0.02)
        if asked.get("stream"):
            say(f'{number} event {{"n": {i}}}')
    if "fail" in text:
        say(
            f"{number} whole 500 "
            + json.dumps({"error": {"message": "the engine failed", "type": "server_error"}})
        )
    elif asked.get("stream"):
        say(f"{number} end")
    else:
        say(f"{number} whole 200 " + json.dumps({"choices": [{"message": {"content": "東京"}}]}))


questions, left = queue.Queue(), set()
assert sys.argv[1] == "engine"
print("pretending with", sys.argv[2], file=sys.stderr, flush=True)
time.sleep(1.5)
threading.Thread(target=listen, daemon=True).start()
say("ready 4096")
while question := questions.get():
    answer(*question)
