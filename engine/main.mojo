"""The engine: `llm chat MODEL` talks in the terminal, `llm serve MODEL` answers programs made for OpenAI's API, `llm say MODEL TEXT...`
answers once and shows where the time goes. The model must have been prepared once by models/."""

from std.sys import argv, exit

from front.answering import Answering
from front.chat import chat, message
from core.engine import Engine, EngineConfig, tenths
from core.json import *
from core.model import Model
from core.picking import Picker
from text.readers import ANSWER
from front.server import serve
from core.system import MIB, seconds
from text.tokenizer import Tokenizer

comptime USAGE = """pixi run chat MODEL           a chat in the terminal
pixi run serve MODEL          answers OpenAI-compatible requests at 127.0.0.1
pixi run say MODEL TEXT...    answers these messages, one after the other, always with the likeliest words
MODEL is a part of the name of one of your models (pixi run models), or a GGUF file. Settings, after it:
  --port N           serve: where to listen (8090)
  --length N         tokens a conversation can have (32768)
  --vram MIB         the most VRAM to use (without it: what is free, less 300)
  --keep MIB         RAM for other conversations (without it: up to 2048, if the PC has it)
  --disk on|off      persist long KV prefixes to SSD (on)
  --spec on|off      N-gram speculative decoding when supported (on)
  --temperature X    chat: 0 for always the likeliest word (without it: as the model's makers say)
  --think on|off     chat: whether to think before an answer (without it: as the model usually does)"""


struct Settings(Movable):
    var words: List[String]
    var named: Value

    def __init__(out self) raises:
        self.words = List[String]()
        self.named = new_object()
        var i = 1
        while i < len(argv()):
            var word = String(argv()[i])
            if word.startswith("--"):
                var name = String(word.removeprefix("--"))
                if name not in ["prepared", "length", "vram", "keep", "port", "temperature", "think", "disk", "spec"] or i + 1 >= len(argv()):
                    raise Error(word, " is not known, or has no value after it")
                self.named.put(name, String(argv()[i + 1]))
                i += 2
            else:
                self.words.append(word^)
                i += 1

    def text(self, name: String, default: String) -> String:
        return self.named.get(name).text if name in self.named else default

    def number(self, name: String, default: Int) raises -> Int:
        return atol(self.named[name].text) if name in self.named else default


def stem(path: String) -> String:
    var parts = path.split("/")
    return String(parts[len(parts) - 1].removesuffix(".gguf"))


def say_all(mut e: Engine, tok: Tokenizer, texts: Span[String, _]) raises:
    var messages = List[Value]()
    for text in texts:
        messages.append(message("user", text))
        var start = seconds()
        var a = Answering(e, tok, tok.chat(Value.of(messages.copy()), Value(), ""), 1000, Picker(), Value(), None, [])
        var first = start
        var shown = String()
        var before = e.counters()
        while not a.finished:
            for p in a.next(e, tok):
                if p.kind == ANSWER:
                    shown += p.text
            if len(a.written) == 1:
                first = seconds()
                before = e.counters()
        for p in a.rest(tok):
            if p.kind == ANSWER:
                shown += p.text
        var n = len(a.written)
        var ms = (seconds() - first) * 1e3 / Float64(max(n - 1, 1))
        var after = e.counters()
        var hits = 100 - 100 * Float64(after.copied - before.copied) / Float64(max(after.needed - before.needed, 1))
        print(t"--- {a.tokens()} prompt tokens, {a.reading.reused} still in memory, the others read in {tenths((first - start) * 1e3)} ms; then {n} tokens at {tenths(ms)} ms, hit rate {tenths(hits)}%")
        print(shown if shown else "(it was still thinking when the room for its answer ran out)", flush=True)
        messages.append(message("assistant", shown))


def run() raises:
    var s = Settings()
    if len(s.words) < 2 or s.words[0] not in ["chat", "serve", "say"]:
        print(USAGE)
        exit(2)
    var path = s.words[1]
    var begin = seconds()
    var model = Model(s.text("prepared", "data/prepared") + "/" + stem(path), path)
    var tok = Tokenizer(model.folder, model.tokens)
    var keep = s.number("keep", -1)
    var cfg = EngineConfig(
        length=s.number("length", 32768),
        vram=s.number("vram", 0) * MIB,
        keep=keep * MIB if keep >= 0 else -1,
        disk_cache=s.text("disk", "on") != "off",
        speculative=s.text("spec", "on") != "off",
    )
    var e = Engine(model^, cfg)
    e.warm_up()
    print(t"{e.slots} of {e.about.experts} experts of each layer in VRAM, room for {e.length} tokens, {e.past.limit // MIB} MiB of RAM for other conversations; ready after {tenths(seconds() - begin)} s", flush=True)
    if s.words[0] == "chat":
        chat(e, tok, atof(s.text("temperature", "-1")), s.text("think", ""))
    elif s.words[0] == "serve":
        serve(e, tok, stem(path), s.number("port", 8090))
    else:
        say_all(e, tok, Span(s.words)[2:])


def main():
    try:
        run()
    except problem:
        print(problem, flush=True)
        exit(1)
