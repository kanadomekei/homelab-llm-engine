"""The engine: `llm MODEL.gguf [settings]` answers the questions that come in through its input (front/service.mojo). The CLI starts it, and
the model must have been prepared once by models/."""

from std.sys import exit

from base.system import MIB, seconds, tenths
from front.arguments import Arguments
from front.service import serve
from runtime.engine import Engine, Settings
from runtime.model import Model
from text.tokenizer import Tokenizer

comptime USAGE = """This is the engine itself, which the CLI starts: pixi run chat, say or serve.
llm MODEL.gguf with the settings --data, --length, --vram, --keep, --disk and --spec"""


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
    var tok = Tokenizer(model.folder)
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
