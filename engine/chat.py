"""A chat in the terminal. Usage: chat.py MODEL [BITS]    (MODEL and BITS as in generate.py; BITS may be left out)

The answer appears while it is written, Ctrl+C stops it, and only what is new in the conversation is read each time.
"""

import signal
import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
try:
    import readline  # noqa: F401    (lets `input` move the cursor and call back earlier lines)
except ImportError:
    pass

from engine.models import open_model, settings
from engine.sampling import sampler

HELP = """/new 新しい会話   /bye 終わる   /help この説明   答えの途中で Ctrl+C を押すと止まる
/think off 考えずにすぐ答える   /think on 考えてから答える"""
EFFORT = {"on": "medium", "off": "none"}  # what /think and --think say -> as in OpenAI's API


def say(*a, end="\n"):
    print(*a, end=end, flush=True)


def faint(text):
    return f"\033[2m{text}\033[0m"


class Stop:
    """`with Stop() as stop:` Ctrl+C sets `stop.asked` instead of breaking into the GPU's work."""

    def __enter__(self):
        self.asked = False
        self.before = signal.signal(signal.SIGINT, self.ask)
        return self

    def ask(self, *_):
        self.asked = True

    def __exit__(self, *_):
        signal.signal(signal.SIGINT, self.before)


def about_thinking(tok, wanted):
    """What the model will do after /think on or off, since not every model can do both."""
    settings = getattr(tok, "settings", lambda effort: {})
    if settings("medium") == settings("none"):
        return "このモデルでは、考えるかどうかを選べません。"
    if wanted == "on":
        return "考えてから答えます。"
    if settings("low") == settings("none"):
        return "このモデルは考えるのをやめられないので、少しだけ考えて答えます。"
    return "考えずに、すぐ答えます。"


def fit(e, tok, messages, effort):
    """The conversation's tokens. Forgets the oldest questions and answers, in `messages` too, if there is no room for an answer."""
    forgotten = 0
    room = min(512, e.max_len // 2)  # tokens kept free for the answer
    if len(tok.chat(messages[-1:], effort=effort)) > e.max_len - room:
        return None  # the new question alone is too long
    while len(ids := tok.chat(messages, effort=effort)) > e.max_len - room:
        del messages[:2]
        forgotten += 1
    if forgotten:
        say(faint(f"（会話が長くなったので、古いやり取りを{forgotten}つ忘れました）"))
    return ids


def answer(e, tok, ids, choose):
    """Writes the answer to the screen as it comes, and returns its text."""
    start, reused, tokens, shown = time.perf_counter(), e.in_memory(ids), [], ""
    reader = tok.reader(ids)
    with Stop() as stop:
        for token in e.stream(ids, e.max_len, tok.ends, choose):
            if not tokens:
                first = time.perf_counter()
            tokens.append(token)
            text = "".join(text for kind, text in reader.add(token) if kind == "answer")
            say(text, end="")
            shown += text
            if not shown and len(tokens) == 8:
                say(faint("（考え中）"))
            if stop.asked:
                break
    ms = (time.perf_counter() - first) * 1e3 / max(len(tokens) - 1, 1)
    say()
    how = "止めました。" if stop.asked else "" if tokens[-1] in tok.ends else "書ける長さがなくなりました。"
    say(
        faint(
            f"（{how}読む: {len(ids)}トークンのうち新しい{len(ids) - reused}を{first - start:.2f}秒、"
            f"書く: {len(tokens)}トークン、1つ{ms:.1f}ms）"
        )
    )
    return shown


def main(model, bits, length, vram, keep, temperature, think):
    e, tok = open_model(model, bits, say, chat=(length, vram, keep))
    choose = sampler(**tok.usual | ({} if temperature is None else {"temperature": temperature}))
    say(HELP)
    if think:
        say(about_thinking(tok, think))
    messages = []
    while True:
        try:
            text = input("\nあなた: ").strip()
        except KeyboardInterrupt:
            say("\n終わるときは /bye")
            continue
        except EOFError:
            say()
            return
        if text == "/bye":
            return
        if text == "/new":
            messages.clear()
            say("新しい会話を始めます。")
        elif text.split()[0] == "/think" and text.split()[1:] in (["on"], ["off"]):
            think = text.split()[1]
            say(about_thinking(tok, think))
        elif text.startswith("/"):
            say(HELP)
        elif text:
            messages.append({"role": "user", "content": text})
            ids = fit(e, tok, messages, EFFORT.get(think))
            if ids is None:
                say("長すぎて読めません。短くしてください。")
                messages.pop()
                continue
            say("AI: ", end="")
            reply = answer(e, tok, ids, choose)
            if reply:
                messages.append({"role": "assistant", "content": reply})
            else:  # it was still thinking
                say("答えがまだ出ていなかったので、この質問はなかったことにします。")
                messages.pop()


if __name__ == "__main__":
    say_how = settings("A chat in the terminal.")
    say_how.add_argument(
        "--temperature",
        type=float,
        help="0: always the likeliest word; without it, as the model's makers say",
    )
    say_how.add_argument(
        "--think",
        choices=EFFORT,
        help="whether to think before an answer; without it, as the model usually does",
    )
    main(**vars(say_how.parse_args()))
