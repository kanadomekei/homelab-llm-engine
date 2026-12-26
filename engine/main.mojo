"""The engine: `llm chat MODEL` talks in the terminal, `llm serve MODEL` answers what the server hands on, `llm say MODEL TEXT...`
answers once and shows where the time goes. The model must have been prepared once by models/."""

from std.sys import argv, exit

from base.json import *
from base.system import MIB, seconds
from front.answering import Answering
from front.chat import chat, message
from front.service import serve
from runtime.engine import Engine, Settings, tenths
from runtime.model import Model
from text.picking import Picker
from text.pieces import ANSWER
from text.tokenizer import Tokenizer

comptime USAGE = """This is the engine itself. The server starts it (server/src/): pixi run chat, say or serve.
llm chat|say|serve MODEL.gguf [TEXT...] with the settings --data, --length, --vram, --keep, --spec, --disk, --temperature and --think"""
comptime KNOWN = ["data", "length", "vram", "keep", "spec", "disk", "temperature", "think"]


struct Arguments(Movable):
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
                if name not in materialize[KNOWN]() or i + 1 >= len(argv()):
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
        var a = Answering(e, tok, tok.chat(Value.of(messages.copy()), Value(), ""), 1000, Picker())
        var shown = String()
        var before = e.counters()
        while not a.finished:
            for p in a.next(e, tok):
                if p.kind == ANSWER:
                    shown += p.text
            if len(a.written) == 1:
                before = e.counters()
        for p in a.rest(tok):
            if p.kind == ANSWER:
                shown += p.text
        var n = len(a.written)
        var ms = a.token_ms()
        var after = e.counters()
        var hits = 100 - 100 * Float64(after.copied - before.copied) / Float64(max(after.needed - before.needed, 1))
        print(t"--- {a.tokens()} prompt tokens, {a.reading.reused} still in memory, the others read in {tenths(a.reading_ms())} ms; then {n} tokens at {tenths(ms)} ms, hit rate {tenths(hits)}%")
        print(shown if shown else "(it was still thinking when the room for its answer ran out)", flush=True)
        messages.append(message("assistant", shown))


def run() raises:
    var s = Arguments()
    if len(s.words) < 2 or s.words[0] not in ["chat", "serve", "say"]:
        print(USAGE)
        exit(2)
    var path = s.words[1]
    var name = stem(path)
    var data = s.text("data", "data")
    var begin = seconds()
    var model = Model(data + "/prepared/" + name, path)
    var tok = Tokenizer(model.folder, model.tokens)
    var keep = s.number("keep", -1)
    # only programs come back with a conversation from before
    var disk = s.text("disk", "on")  # or "off", or another folder
    var saved = (data + "/conversations" if disk == "on" else disk) + "/" + name if s.words[0] == "serve" and disk != "off" else ""
    var how = Settings(
        s.number("length", 32768),
        vram=s.number("vram", 0) * MIB,
        keep=keep * MIB if keep >= 0 else -1,
        saved=saved^,
        drafts=s.text("spec", "on") != "off",
    )
    var e = Engine(model^, how)
    e.warm_up()
    print(t"{e.slots} of {e.about.experts} experts of each layer in VRAM, room for {e.length} tokens, {e.past.limit // MIB} MiB of RAM for other conversations; ready after {tenths(seconds() - begin)} s", flush=True)
    if s.words[0] == "chat":
        chat(e, tok, atof(s.text("temperature", "-1")), s.text("think", ""))
    elif s.words[0] == "say":
        say_all(e, tok, Span(s.words)[2:])
    else:
        serve(e, tok, name)
        var t = seconds()
        var n = e.past.store()
        if n:
            print(t"{n} conversations put on the SSD in {tenths(seconds() - t)} s", flush=True)


def main():
    try:
        run()
    except problem:
        print(problem, flush=True)
        exit(1)
