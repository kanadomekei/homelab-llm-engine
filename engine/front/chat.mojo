"""A chat in the terminal. The answer appears while it is written, Ctrl+C stops it, and only what is new is read each time."""

from front.answering import Answering
from core.engine import Engine, tenths
from core.json import *
from core.picking import Picker
from text.readers import ANSWER
from core.system import seconds
from front.terminal import *
from text.tokenizer import Tokenizer

comptime HELP = """/new 新しい会話   /bye 終わる   /help この説明   答えの途中で Ctrl+C を押すと止まる
/think off 考えずにすぐ答える   /think on 考えてから答える"""


def effort_of(think: String) -> String:
    """What /think and --think say, as in OpenAI's API."""
    return "medium" if think == "on" else "none" if think == "off" else ""


def about_thinking(tok: Tokenizer, wanted: String) raises -> String:
    """What the model will do after /think on or off, since not every model can do both."""
    if tok.thinks_the_same("medium", "none"):
        return "このモデルでは、考えるかどうかを選べません。"
    if wanted == "on":
        return "考えてから答えます。"
    if tok.thinks_the_same("low", "none"):
        return "このモデルは考えるのをやめられないので、少しだけ考えて答えます。"
    return "考えずに、すぐ答えます。"


def message(role: String, text: String) -> Value:
    var m = new_object()
    m.put("role", role)
    m.put("content", text)
    return m^


def fit(e: Engine, tok: Tokenizer, mut messages: List[Value], effort: String) raises -> List[Int]:
    """The conversation's tokens. Forgets the oldest questions and answers, in `messages` too, if there is no room for an answer.
    None at all: the new question alone is too long."""
    var room = min(512, e.length // 2)  # tokens kept free for the answer
    if len(tok.chat(Value.of([messages[len(messages) - 1].copy()]), Value(), effort)) > e.length - room:
        return []
    var forgotten = 0
    var ids = tok.chat(Value.of(messages.copy()), Value(), effort)
    while len(ids) > e.length - room:
        _ = messages.pop(0)
        _ = messages.pop(0)
        forgotten += 1
        ids = tok.chat(Value.of(messages.copy()), Value(), effort)
    if forgotten:
        say(faint(String(t"（会話が長くなったので、古いやり取りを{forgotten}つ忘れました）")))
    return ids^


def answer(mut e: Engine, tok: Tokenizer, mut t: Terminal, var ids: List[Int], var picker: Picker) raises -> String:
    """Writes the answer to the screen as it comes, and returns its text."""
    var start = seconds()
    var first = start
    var shown = String()
    var stopped = False
    var a = Answering(e, tok, ids^, e.length, picker^, Value(), None, [])
    while not a.finished and not stopped:
        for p in a.next(e, tok):
            if p.kind == ANSWER:
                say(p.text, end="")
                shown += p.text
        if len(a.written) == 1:
            first = seconds()
        if not shown and len(a.written) == 8:
            say(faint("（考え中）"))
        stopped = t.stop_asked()
    var n = len(a.written)
    var ms = (seconds() - first) * 1e3 / Float64(max(n - 1, 1))
    say("")
    var how = "止めました。" if stopped else "" if a.complete else "書ける長さがなくなりました。"
    var read = Float64(Int((first - start) * 100 + 0.5)) / 100
    say(faint(String(t"（{how}読む: {a.tokens()}トークンのうち新しい{a.tokens() - a.reading.reused}を{read}秒、書く: {n}トークン、1つ{tenths(ms)}ms）")))
    return shown^


def chat(mut e: Engine, tok: Tokenizer, temperature: Float64, var think: String) raises:
    """`temperature`: less than 0 for what the model's makers say."""
    var u = tok.usual.copy()
    var warm = temperature if temperature >= 0 else u["temperature"].as_float()
    say(HELP)
    if think:
        say(about_thinking(tok, think))
    var messages = List[Value]()
    var t = Terminal()
    try:
        while True:
            say("")
            var line = t.ask("あなた: ")
            if line.stopped:
                say("\n終わるときは /bye")
                continue
            if line.closed:
                say("")
                break
            var text = String(line.text.strip())
            if text == "/bye":
                break
            if text == "/new":
                messages.clear()
                say("新しい会話を始めます。")
            elif text == "/think on" or text == "/think off":
                think = "on" if text == "/think on" else "off"
                say(about_thinking(tok, think))
            elif text.startswith("/"):
                say(HELP)
            elif text:
                messages.append(message("user", text))
                var ids = fit(e, tok, messages, effort_of(think))
                if len(ids) == 0:
                    say("長すぎて読めません。短くしてください。")
                    _ = messages.pop()
                    continue
                say("AI: ", end="")
                var p = Picker(warm, u["top_k"].number, u["top_p"].as_float(), u["min_p"].as_float())
                var reply = answer(e, tok, t, ids^, p^)
                if reply:
                    messages.append(message("assistant", reply))
                else:  # it was still thinking
                    say("答えがまだ出ていなかったので、この質問はなかったことにします。")
                    _ = messages.pop()
    finally:
        t.close()
