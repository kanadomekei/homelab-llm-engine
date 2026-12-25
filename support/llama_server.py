"""Runs llama.cpp's server in a container of its own, so that the chat server is left alone. Outside the MAX container; needs no packages.

LLAMA_CONTAINER in the environment is the command that has the image, if it is not docker (for example a podman wrapper).
"""

import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

DIGEST = "sha256:830d4c5f371f23cab1ea785be3696a8384b4ff24aaa355dc385d74316321bb3f"  # llama.cpp build 13597
IMAGE = "ghcr.io/mostlygeek/llama-swap@" + DIGEST
CACHE_LINES = r"MoE cache size|within the graph|hit rate|not cached|MoE cache is disabled|slots \("


def limits(cpus, memory):
    """Container options for measurements: a share of the CPU, and memory that the GPU may read."""
    return f"--no-healthcheck --cpus {cpus} --cpu-shares 512 --ulimit memlock=-1".split() + memory_limit(
        memory
    )


def room_for(gguf):
    """Enough memory for all of a model's experts and what llama.cpp needs besides."""
    return f"{max(22, gguf.stat().st_size // 10**9 + 4)}g"


def memory_limit(memory):
    return ["--memory", memory, "--memory-swap", memory]


class ServerError(SystemExit):
    """The server did not start. Ends the script with its last words, unless caught."""


class LlamaServer:
    """`with LlamaServer(...) as server:` starts it and waits until it is ready. In the end the container is removed."""

    def __init__(
        self, gguf, args, options=(), *, name="llama-compare", port=18099, command=None, image=IMAGE, wait=400
    ):
        """`args` go to llama-server, `options` to the container. The file's folder is visible, for a GGUF in several pieces."""
        self.gguf, self.args, self.options = Path(gguf).resolve(), list(args), list(options)
        self.name, self.port, self.image, self.wait = name, port, image, wait
        self.command = command or os.environ.get("LLAMA_CONTAINER", "docker")

    def run(self, *args):
        return subprocess.run([self.command, *args], capture_output=True, text=True)

    def __enter__(self):
        started = time.time()
        r = self.run(
            *("run", "-d", "--name", self.name, "--device", "nvidia.com/gpu=all"),
            *("-p", f"127.0.0.1:{self.port}:8080", *self.options, "-v", f"{self.gguf.parent}:/models:ro"),
            *("--entrypoint", "/app/llama-server", self.image),
            *("-m", f"/models/{self.gguf.name}", "--host", "0.0.0.0", *self.args),
        )
        if r.returncode:
            raise ServerError(r.stderr)
        try:
            while not self.healthy():
                if not self.run("ps", "-q", "--filter", f"name={self.name}").stdout:
                    raise ServerError("llama-server stopped:\n" + self.log()[-2500:])
                if time.time() - started > self.wait:
                    raise ServerError(f"llama-server was not ready after {self.wait} s")
                time.sleep(1)
        except BaseException:
            self.__exit__()
            raise
        self.ready_in = time.time() - started
        return self

    def __exit__(self, *_):
        self.run("rm", "-f", self.name)

    def healthy(self):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2)
            return True
        except OSError:
            return False

    def open(self, path, body):
        """Sends a request and returns the open answer, to read as it comes."""
        url, kind = f"http://127.0.0.1:{self.port}{path}", {"Content-Type": "application/json"}
        return urllib.request.urlopen(
            urllib.request.Request(url, json.dumps(body).encode(), kind), timeout=600
        )

    def ask(self, path, body):
        return json.loads(self.open(path, body).read())

    def complete(self, prompt, new, **more):
        """Continues `prompt` (tokens) by exactly `new` tokens, always the likeliest."""
        fixed = {"temperature": 0, "ignore_eos": True, "cache_prompt": False}
        return self.ask("/completion", {"prompt": prompt, "n_predict": new, **fixed, **more})

    def log(self):
        r = self.run("logs", self.name)
        return r.stdout + r.stderr

    def stop(self, seconds=30):
        """A clean stop, which makes the server print the cache's statistics. Returns everything it printed."""
        self.run("stop", "-t", str(seconds), self.name)
        return self.log()


def cache_report(log):
    """The lines of the log about the expert cache."""
    return [x.strip()[:200] for x in log.splitlines() if re.search(CACHE_LINES, x)]


def vram_used():
    """MiB in use on the GPU, by all programs."""
    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.check_output(query))


def in_turn(names, rounds):
    """(round, name) pairs. The order is reversed every other round, so that a slow drift hits all alike."""
    for n in range(rounds):
        for name in names if n % 2 == 0 else names[::-1]:
            yield n, name


def result_of(command, **more):
    """Runs one of our scripts that prints a line `RESULT ` with JSON, and returns that."""
    r = subprocess.run(command, capture_output=True, text=True, **more)
    lines = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    if not lines:
        raise SystemExit(r.stdout[-2000:] + r.stderr[-2000:])
    return json.loads(lines[0][7:])
