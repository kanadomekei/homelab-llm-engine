"""The engine: `llm MODEL.gguf [settings]` answers the questions that come in through its input (front/service.mojo). The CLI starts it, and
the model must have been prepared once by models/."""

from std.sys import argv, exit

from base.system import MIB, seconds, tenths
from front.service import serve
from runtime.engine import Engine, Settings
from runtime.model import Model
from text.tokenizer import Tokenizer

comptime USAGE = """This is the engine itself, which the CLI starts: pixi run chat, say or serve.
llm MODEL.gguf with the settings --data, --length, --vram, --keep, --disk and --spec"""
comptime KNOWN = ["data", "length", "vram", "keep", "disk", "spec"]


struct Arguments(Movable):
    var path: String
    var names: List[String]
    var values: List[String]

    def __init__(out self) raises:
        self.path = String(argv()[1]) if len(argv()) > 1 else String()
        self.names = List[String]()
        self.values = List[String]()
        for i in range(2, len(argv()), 2):
            var name = String(argv()[i].removeprefix("--"))
            if name not in materialize[KNOWN]() or i + 1 >= len(argv()):
                raise Error(argv()[i], " is not known, or has no value after it")
            self.names.append(name)
            self.values.append(String(argv()[i + 1]))

    def text(self, name: String, default: String) -> String:
        for i in range(len(self.names)):
            if self.names[i] == name:
                return self.values[i]
        return default

    def number(self, name: String, default: Int) raises -> Int:
        return atol(self.text(name, String(default)))


def stem(path: String) -> String:
    var parts = path.split("/")
    return String(parts[len(parts) - 1].removesuffix(".gguf"))


def run() raises:
    var s = Arguments()
    if not s.path or s.path.startswith("--"):
        print(USAGE)
        exit(2)
    var name = stem(s.path)
    var data = s.text("data", "data")
    var begin = seconds()
    var model = Model(data + "/prepared/" + name, s.path)
    var tok = Tokenizer(model.folder, model.tokens)
    var keep = s.number("keep", -1)
    var disk = s.text("disk", "on")  # or "off", or another folder
    var how = Settings(
        s.number("length", 32768),
        vram=s.number("vram", 0) * MIB,
        keep=keep * MIB if keep >= 0 else -1,
        saved="" if disk == "off" else (data + "/conversations" if disk == "on" else disk) + "/" + name,
        drafts=s.text("spec", "on") != "off",
    )
    var e = Engine(model^, how)
    e.warm_up()
    print(t"{e.experts.slots} of {e.about.experts} experts of each layer in VRAM, room for {e.length} tokens, {e.past.limit // MIB} MiB of RAM for other conversations; ready after {tenths(seconds() - begin)} s", flush=True)
    serve(e, tok)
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
