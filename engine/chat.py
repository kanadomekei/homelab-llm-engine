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

from engine.models import open_model

HELP = "/new 新しい会話   /bye 終わる   /help この説明   答えの途中で Ctrl+C を押すと止まる"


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


def fit(e, encode, messages):
    """The conversation's tokens. Forgets the oldest questions and answers, in `messages` too, if there is no room for an answer."""
    forgotten = 0
    room = min(512, e.max_len // 2)  # tokens kept free for the answer
    if len(encode(messages[-1:])) > e.max_len - room:
        return None  # the new question alone is too long
    while len(ids := encode(messages)) > e.max_len - room:
        del messages[:2]
        forgotten += 1
    if forgotten:
        say(faint(f"（会話が長くなったので、古いやり取りを{forgotten}つ忘れました）"))
    return ids


def answer(e, ids, decode, ends):
    """Writes the answer to the screen as it comes, and returns its text."""
    start, reused, tokens, shown = time.perf_counter(), e.in_memory(ids), [], ""
    with Stop() as stop:
        for token in e.stream(ids, e.max_len, ends):
            if not tokens:
                first = time.perf_counter()
            tokens.append(token)
            text = decode([t for t in tokens if t not in ends])
            if not text and len(tokens) == 8:
                say(faint("（考え中）"))
            # a character can take several tokens; until the last one comes it ends in this sign
            if len(text) > len(shown) and not text.endswith("\ufffd"):
                say(text[len(shown) :], end="")
                shown = text
            if stop.asked:
                break
    ms = (time.perf_counter() - first) * 1e3 / max(len(tokens) - 1, 1)
    say()
    how = "止めました。" if stop.asked else "" if tokens[-1] in ends else "書ける長さがなくなりました。"
    say(
        faint(
            f"（{how}読む: {len(ids)}トークンのうち新しい{len(ids) - reused}を{first - start:.2f}秒、"
            f"書く: {len(tokens)}トークン、1つ{ms:.1f}ms）"
        )
    )
    return shown


def main(model, bits=None):
    e, encode, decode, ends = open_model(
        model, int(bits or (4 if model.endswith(".gguf") else 8)), say, chat=True
    )
    say(HELP)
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
        elif text.startswith("/"):
            say(HELP)
        elif text:
            messages.append({"role": "user", "content": text})
            ids = fit(e, encode, messages)
            if ids is None:
                say("長すぎて読めません。短くしてください。")
                messages.pop()
                continue
            say("AI: ", end="")
            reply = answer(e, ids, decode, ends)
            if reply:
                messages.append({"role": "assistant", "content": reply})
            else:  # it was still thinking
                say("答えがまだ出ていなかったので、この質問はなかったことにします。")
                messages.pop()


if __name__ == "__main__":
    main(*sys.argv[1:])
