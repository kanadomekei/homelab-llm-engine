"""What the server's tests have in common: finding the engine of one server. Others may run on this PC, such as the one of the daily chat, and
have the same name: a test that looks for the name could measure them, or even kill them."""

import random
import socket
import subprocess
from pathlib import Path


def free_port():
    """Another one for every run: the same test may be running in another copy of this repository. Not one that the system gives to clients."""
    while True:
        port = random.randrange(20000, 32000)
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                pass


def engines(server):
    """The process numbers of the engines that the server with this process number has started: none or one, if all is right."""
    try:
        children = Path(f"/proc/{server}/task/{server}/children").read_text().split()
    except OSError:
        return []  # the server has ended
    return [pid for child in children if (pid := engine_behind(int(child)))]


def engine_behind(child):
    """A server starts `skiff engine`, which has systemd run the engine itself in a unit that is named after it (cli/src/limited.rs). An engine
    that only pretends is the child itself. 0 if there is none yet, or none any more."""
    try:
        words = Path(f"/proc/{child}/cmdline").read_text().split("\0")
    except OSError:
        return 0
    if any(word.endswith("pretend_engine.py") for word in words):
        return child
    ask = ["systemctl", "--user", "show", "--property=MainPID", "--value", f"llm-{child}"]
    return int(subprocess.run(ask, capture_output=True, text=True).stdout.strip() or 0)


def is_alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def server_at(port):
    """The process number of the server that listens at this port of the PC."""
    ask = ["ss", "--no-header", "--listening", "--tcp", "--numeric", "--processes", f"sport = :{port}"]
    said = subprocess.run(ask, capture_output=True, text=True, check=True).stdout
    if "pid=" not in said:
        raise SystemExit(f"there is no server of yours at port {port}")
    return int(said.split("pid=")[1].split(",")[0])
