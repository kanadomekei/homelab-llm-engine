"""Types into `skiff chat` as in a terminal, and looks at what appears: with an engine of its own, and through the server.

Usage: pixi run test-chat    with an engine that only pretends (pretend_engine.py): needs no GPU, half a minute
"""

import os
import pty
import select
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tests.server.common import free_port
from tests.server.pretend_engine import pretend_root

CLI = Path(__file__).resolve().parents[2] / "data/cargo/release/skiff"
PORT = free_port()
failed = 0


def check(name, ok, seen=""):
    global failed
    failed += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {name}   {'' if ok else repr(seen)[-600:]}", flush=True)


class Chat:
    def __init__(self, *settings):
        self.pid, self.screen = pty.fork()
        if self.pid == 0:
            os.execve(CLI, ["skiff", "chat", "model-a", "--port", str(PORT), *settings], env)
        self.seen = ""  # since the last key

    def until(self, text, seconds=10):
        """Whether this appears."""
        end = time.time() + seconds
        while text not in self.seen and time.time() < end:
            if select.select([self.screen], [], [], 0.1)[0]:
                try:
                    self.seen += os.read(self.screen, 65536).decode(errors="replace")
                except OSError:
                    break  # it has ended
        return text in self.seen

    def type(self, keys):
        self.seen = ""
        os.write(self.screen, keys.encode())

    def ask(self, name, keys, *expected):
        """Types a line. All of these must appear, and then the question for the next line."""
        self.type(keys + "\r")
        ok = all([self.until(text) for text in expected])
        after = self.seen.rfind(expected[-1]) if expected else 0
        while ok and "あなた: " not in self.seen[after:]:
            before = len(self.seen)
            self.until("nothing like this", 0.3)
            ok = len(self.seen) > before
        check(name, ok, self.seen)

    def ended(self):
        end = time.time() + 10
        while time.time() < end:
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                return os.waitstatus_to_exitcode(status) == 0
            self.until("nothing like this", 0.1)
        os.kill(self.pid, signal.SIGKILL)
        return False


def engines():
    out = subprocess.run(
        ["pgrep", "-f", f"pretend_engine.py engine {folder}"], capture_output=True, text=True
    ).stdout
    return len(out.split())


def talk(name, *settings):
    chat = Chat(*settings)
    check(f"{name}: it begins", chat.until("あなた: "), chat.seen)
    chat.ask("a question", "日本の首都は？", "AI: 東京", "読む: 10トークンのうち新しい10を0.01秒")
    chat.ask("the next one goes on from it", "もう一度", "AI: 東京", "読む: 30トークン")
    chat.ask("a line is changed before Enter", "x/hel\x1b[D\x1b[D\x1b[D\x1b[D\x7f\x05p", "この説明")
    chat.ask("the line before comes back", "\x1b[A\x1b[A", "もう一度", "AI: 東京")
    chat.ask("old questions are forgotten", "more", "古いやり取りを1つ忘れました", "読む: 50トークン")
    chat.ask("and stay so", "more", "古いやり取りを1つ忘れました", "読む: 50トークン")
    chat.ask("/new", "/new", "新しい会話を始めます。")
    chat.ask("from the beginning", "hello", "読む: 10トークン")
    chat.ask("too long", "too long", "長すぎて読めません。")
    chat.ask("and forgotten", "hello", "読む: 30トークン")
    chat.ask("/think", "/think off", "少しだけ考えて答えます。")
    chat.ask("a long thought", "think", "（考え中）", "東京")
    chat.ask("an engine that fails", "fail", "答えられませんでした: the engine failed")

    chat.type("a story\r")
    begun = chat.until("AI: 0 1 2")
    chat.type("\x03")
    check(
        "Ctrl+C stops an answer", begun and chat.until("止めました。") and chat.until("あなた: "), chat.seen
    )
    chat.ask("and the next one comes", "hello", "AI: 東京")
    chat.type("abc\x03")
    check("Ctrl+C while typing", chat.until("終わるときは /bye") and chat.until("あなた: "), chat.seen)
    chat.type("a story\r")
    begun = chat.until("AI: 0 1 2")
    chat.type("early\r")  # while the answer is written
    os.write(chat.screen, b"\x03")
    check("what was typed meanwhile is the next line", begun and chat.until("AI: 東京"), chat.seen)
    return chat


with tempfile.TemporaryDirectory() as folder:
    env = os.environ | pretend_root(folder, ["model-a"]) | {"ENGINE_API_KEY": "test-key", "TERM": "xterm"}
    assert not engines(), "an engine is running already"

    chat = talk("an engine of its own")
    subprocess.run(["pkill", "-KILL", "-f", f"pretend_engine.py engine {folder}"])
    time.sleep(0.5)
    chat.ask("the engine died: a new one is started", "hello", "AI: 東京")
    chat.type("/bye\r")
    check("/bye ends it, and the engine", chat.ended() and not engines())

    log = subprocess.DEVNULL
    server = subprocess.Popen([CLI, "serve", "--port", str(PORT)], env=env, stdout=log, stderr=log)
    try:
        time.sleep(0.5)
        chat = talk("through the server")
        check("the server's engine is used", engines() == 1)
        chat.type("\x04")
        check("Ctrl+D ends it, but not the engine", chat.ended() and engines() == 1)

        command = [CLI, "say", "model-a", "one", "two", "--port", str(PORT)]
        out = subprocess.run(command, env=env, capture_output=True, text=True)
        check("say", out.stdout.count("東京") == 2 and "--- 30 prompt tokens" in out.stdout, out)
        out = subprocess.run([*command, "--length", "9"], env=env, capture_output=True, text=True)
        check("settings for an engine that cannot be", out.returncode == 1 and "GPU" in out.stderr, out)
        out = subprocess.run(command, env=env | {"ENGINE_API_KEY": "x"}, capture_output=True, text=True)
        check("a wrong key", out.returncode == 1 and "API key" in out.stderr, out)
        out = subprocess.run(
            [*command[:3], "think", *command[5:], "--think-limit", "x"],
            env=env,
            capture_output=True,
            text=True,
        )
        check("a limit that is no number", out.returncode == 1 and "--think-limit" in out.stderr, out)
        command = [CLI, "chat", "model-a", "--port", str(PORT)]
        lines = "one\n/think on\ntwo"
        out = subprocess.run(command, env=env, input=lines, capture_output=True, text=True).stdout
        check("lines from a file", out.count("東京") == 2 and "\x1b[J" not in out, out)
    finally:
        server.terminate()
        server.wait(20)
    check("the server ends", not engines())
print(f"{failed} failed")
sys.exit(bool(failed))
