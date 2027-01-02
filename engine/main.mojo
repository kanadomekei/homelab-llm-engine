"""The engine: `llm MODEL.gguf [settings]` answers the questions that come in through its input (front/service.mojo). The CLI starts it, and
the model must have been prepared once by models/."""

from std.sys import exit

from base.system import MIB, seconds, tenths
from front.arguments import Arguments
from front.service import serve
from runtime.engine import Engine, Settings
from runtime.measuring import measure
from runtime.prepared import Prepared
from text.tokenizer import Tokenizer

comptime USAGE = """This is the engine itself, which the CLI starts: pixi run chat, say or serve.
llm MODEL.gguf --prepared FOLDER, and the settings --data, --length, --vram, --keep, --disk, --spec and --chunk"""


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
    var only_measure = s.is_on("measure", "off")
    var keep = s.number("keep", -1, least=-1)
    var disk = s.text("disk", "on")  # or "off", or another folder
    var how = Settings(
        s.number("length", 32768, least=1),
        vram=s.number("vram", 0) * MIB,
        keep=keep * MIB if keep >= 0 else -1,
        saved="" if disk == "off" else (data + "/conversations" if disk == "on" else disk) + "/" + name,
        drafts=s.is_on("spec", "on"),
        chunk=s.number("chunk", 0),
    )
    var model = Prepared(s.text("prepared", ""), s.path)
    if only_measure:  # once, after it was prepared
        measure(model^)
        return
    var tok = Tokenizer(model.folder)
    var e = Engine(model^, how)
    e.warm_up()
    var where = String(e.experts.slots, " of ", e.about.experts, " experts of each layer in VRAM, ") if e.about.experts else String()
    print(t"{where}room for {e.length} tokens, {e.past.ram.limit // MIB} MiB of RAM for other conversations; ready after {tenths(seconds() - begin)} s", flush=True)
    if e.keeps_what_it_can and e.past.forgets(e.length):
        print("that is so little that conversations will be forgotten; the engine looks for more before each question", flush=True)
    if e.ready:
        print(t"{e.ready} of the experts used most last time are there already", flush=True)
    serve(e, tok)
    e.save_usage()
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
