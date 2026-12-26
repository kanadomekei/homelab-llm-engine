"""Gives a model marks: lm-evaluation-harness asks it questions with known answers, through our server, and counts the right ones.

Usage: pixi run score MODEL                      50 questions of each of two exams: a few minutes
       pixi run score MODEL full                 250 of each of three: half an hour or more, for differences of a few points
       pixi run score MODEL [full] --think       the model thinks before each answer: several times longer

It starts an engine of its own and stops it in the end. The marks and all answers stay in data/scores/results/. If the same exam was taken
before, it says which questions came out differently: after a change in the engine, that tells more than the marks do.
"""

import argparse
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCORES = ROOT / "data/scores"
EXAMS = {  # name: (what it is, which of its marks counts). The sums are in tools/measure/exams/, ifeval is lm-eval's own
    "sums_en": ("sums in words, English", "right"),
    "sums_ja": ("sums in words, Japanese", "right"),
    "ifeval": ("follows instructions, English", "prompt_level_strict_acc"),
}
QUICK, FULL = (["sums_en", "sums_ja"], 50), (list(EXAMS), 250)
START = (
    1000  # seconds; the engine's own limit is 900, as the first time it is compiled and the model prepared
)
MOST = 4096  # tokens in one answer, with what the model thinks


def main():
    p = argparse.ArgumentParser(prog="pixi run score", description="Gives a model marks.")
    p.add_argument("model", help="a part of a model's name, such as gpt-oss")
    p.add_argument("size", nargs="?", choices=["quick", "full"], default="quick")
    p.add_argument("--think", action="store_true", help="think before each answer")
    asked = p.parse_args()
    exams, limit = FULL if asked.size == "full" else QUICK

    with Server(asked.model) as server:
        kind = asked.size + ("-think" if asked.think else "")
        folder = SCORES / "results" / server.model / kind
        before = max((d for d in folder.glob("*") if (d / "done").exists()), default=None)
        out = folder / time.strftime("%Y%m%d-%H%M%S")
        out.mkdir(parents=True)
        print(f"{server.model}: {len(exams)} exams of {limit} questions", flush=True)
        started = time.time()
        ask(server, exams, limit, "medium" if asked.think else "none", out)
        print(f"\n{server.model}, {kind}, {(time.time() - started) / 60:.1f} minutes")
    report(exams, limit, out, before)
    (out / "done").touch()
    print(f"\nAll answers: {out.relative_to(ROOT)}")


class Server:
    """`with Server(name) as server:` has the engine running with that model."""

    def __init__(self, name):
        self.name, self.log = name, tempfile.TemporaryFile("w+")

    def __enter__(self):
        leave_room()
        print("starting the engine (the first time also compiles it)", flush=True)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        cli = ROOT / "data/cargo/release/llm-cli"
        env = {k: v for k, v in os.environ.items() if k != "ENGINE_API_KEY"}
        self.process = subprocess.Popen(
            [cli, "serve", self.name, "--port", str(self.port), "--disk", "off"],
            env=env,
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        try:
            while (up := call(self.port, "/health")) is None:
                if self.process.poll() is not None:
                    raise self.problem()
                time.sleep(0.2)
            # waits until the engine is ready
            self.model = up["running"] or (call(self.port, "/load", {"model": self.name}) or {}).get("model")
            if self.model is None:
                raise self.problem()
        except BaseException:
            self.__exit__()
            raise
        return self

    def problem(self):
        self.log.seek(0)
        return SystemExit("The engine did not start:\n" + self.log.read()[-2000:])

    def __exit__(self, *_):
        self.process.terminate()
        self.process.wait()


def call(port, path, body=None):
    """What a server on this PC answers, or None."""
    data = None if body is None else json.dumps(body).encode()
    try:
        url, kind = f"http://127.0.0.1:{port}{path}", {"Content-Type": "application/json"}
        with urllib.request.urlopen(urllib.request.Request(url, data, kind), timeout=START) as r:
            return json.load(r)
    except (OSError, ValueError):
        return None


def leave_room():
    """Two engines do not fit on the GPU."""
    if now := (call(8090, "/health") or {}).get("running"):
        raise SystemExit(
            f"The server on port 8090 has {now} on the GPU. When you no longer need it, stop its engine:\n"
            "    curl -X POST http://127.0.0.1:8090/unload      (with a key: -H 'Authorization: Bearer KEY')"
        )


def ask(server, exams, limit, effort, out):
    """Has lm-eval ask all the questions. It runs in an environment of its own, with its files in data/scores/."""
    keep = {"HF_HOME": SCORES / "datasets", "NLTK_DATA": SCORES / "nltk"}
    for folder in keep.values():
        folder.mkdir(parents=True, exist_ok=True)
        folder.chmod(0o700)  # NLTK keeps nothing in a folder that others may write to
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {k: str(v) for k, v in keep.items()}
    env |= {"HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "TOKENIZERS_PARALLELISM": "false"}
    env["OPENAI_API_KEY"] = "none"
    url = f"http://127.0.0.1:{server.port}/v1/chat/completions"
    command = [ROOT / ".pixi/envs/score/bin/lm-eval", "run", "--model", "local-chat-completions"]
    command += ["--model_args", f"model={server.model}", f"base_url={url}"]
    command += ["num_concurrent=1", "tokenized_requests=False", "timeout=600"]
    command += [
        "--include_path",
        ROOT / "tools/measure/exams",
        "--tasks",
        *exams,
        "--limit",
        str(limit),
        "--apply_chat_template",
    ]
    command += ["--gen_kwargs", "temperature=0", f"max_gen_toks={MOST}", f"reasoning_effort={effort}"]
    command += ["--log_samples", "--output_path", out]
    with open(out / "log.txt", "w") as log:
        p = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            log.write(line)
            if step := re.search(r"(\d+/\d+) \[(\S+?)<(\S+?),", line):  # its progress
                done, spent, left = step.groups()
                print(
                    f"\r{done} questions, {spent} so far, {left} to go   ",
                    end="",
                    flush=True,
                    file=sys.stderr,
                )
    print(file=sys.stderr)
    if p.wait():
        print((out / "log.txt").read_text()[-2000:])
        raise SystemExit("lm-eval failed")


def answers(folder, exam):
    """{question's number: (was it right, the whole answer)}"""
    found = {}
    for file in folder.rglob(f"samples_{exam}_*.jsonl"):
        for line in file.read_text().splitlines():
            one = json.loads(line)
            found[one["doc_id"]] = bool(one[EXAMS[exam][1]]), one["resps"][0][0]
    return found


def report(exams, limit, out, before):
    print(f"{'':32s} {'right':>9s} {'':>6s} {'give or take':>12s} {'no answer':>10s}")
    for exam in exams:
        now = answers(out, exam)
        if len(now) != limit:
            raise SystemExit(f"{exam}: {len(now)} answers instead of {limit}")
        right = sum(ok for ok, _ in now.values())
        share = right / limit
        # a 95% range (Wilson's), which also holds when nearly all are right
        wide = 1.96 * math.sqrt(share * (1 - share) / limit + 0.98**2 / limit**2) / (1 + 1.96**2 / limit)
        silent = sum(not text for _, text in now.values())  # the thinking took all the tokens
        print(f"{EXAMS[exam][0]:32s} {right:4d}/{limit:<4d} {share:6.1%} {wide:12.1%} {silent:10d}")
    if before is None:
        return
    print(f"\nSince {before.name}:")
    for exam in exams:
        now, then = answers(out, exam), answers(before, exam)
        both = now.keys() & then.keys()
        lost = sorted(i for i in both if then[i][0] and not now[i][0])
        won = sorted(i for i in both if now[i][0] and not then[i][0])
        same = sum(now[i][1] == then[i][1] for i in both)
        print(f"{EXAMS[exam][0]:32s} {same}/{len(both)} answers word for word the same", end="")
        print(f"; now wrong: {lost or 'none'}; now right: {won or 'none'}")


if __name__ == "__main__":
    main()
