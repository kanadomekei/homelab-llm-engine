"""Checks that what models/ writes about a model is read right, without a model and without asking the GPU: a made-up one, then the same with
each part missing or without sense, which must be an error that names it. And that whoever reads the experts says which file is wrong.

Usage: test_prepared CASES.json"""

from std.os import makedirs, rmdir
from std.sys import argv, exit

from base.json import *
from base.system import File, Room, Writer, read_text, remove_file
from chance import say
from runtime.experts import check_form, read_experts
from runtime.prepared import LEAST_CHUNK, MEASURED, Prepared

comptime NAME = "/made-up-0000"


def refused(v: Value) -> String:
    """What is said about it, or "" if it is taken."""
    try:
        _ = Prepared(v)
        return ""
    except problem:
        return String(problem)


def with_part(v: Value, name: String, var part: Value) -> Value:
    var out = v.own()
    out.put(name, part^)
    return out^


def as_it_stands(v: Value) raises -> Bool:
    """Every number of the made-up model arrives where it belongs."""
    var p = Prepared(v)
    var good = p.gpu == "sm_0" and p.file_sizes == [448, 312] and p.chunk == 2048 and p.layers == 3 and p.dim == 32 and p.vocab == 9 and p.window == 4
    good &= p.weight_names == ["model.last.weight", "model.head.weight"] and p.weight_places == [0, 256] and p.weight_bytes == 600
    good &= len(p.inputs) == 17 and p.inputs[16] == "experts.2.b" and p.working == 0
    good &= len(p.memories) == 3 and p.memories[1].size() == 2 * 2052 * 2 * 16 and p.memories[2].size() == 256
    good &= p.words.rows == 10 and p.words.row_bytes() == 34 and p.words_scale == 1.5
    good &= p.pairs.value().end == 8 and p.pairs.value().sizes == [3, 3] and p.beside == 64 and p.row_width() == 96
    good &= p.experts == 2 and p.first_with_experts == 1 and p.expert_forms == ["q4_0", "q4_0"]
    good &= len(p.expert_files) == 2 and len(p.expert_files[1][0]) == 2 and p.expert_files[1][0][1].place == 36
    good &= p.expert_bytes(0, 0) == 36 and p.expert_bytes(1, 1) == 18 and p.slot_bytes() == 108
    p.set_length(700)
    good &= p.memories[0].positions() == 700 and p.memories[1].positions() == 2052
    for l in range(2):
        check_form(p, l)
    return say(good, "a model as models/ describes it")


def missing(v: Value) raises -> Bool:
    for i in range(len(v)):
        var name = v.keys[][i]
        if name == "version":
            continue  # `in_a_folder`
        var less = v.own()
        _ = less.keys[].pop(i)
        _ = less.items[].pop(i)
        if name not in refused(less):
            return say(False, String("without '", name, "': ", refused(less)))
    return say(len(v) == 20, "a part that is missing is named")


def senseless(v: Value) raises -> Bool:
    var tried = 0
    # of every kind, in the place of each part
    for i in range(len(v)):
        var name = v.keys[][i]
        if name == "version":
            continue
        for other in ["-1", "0.5", '"?"', "true", "[-1]", "[[]]", '{"?": "?"}', "null"]:
            if (name == "pairs" and other == "null") or (other == '"?"' and name in ["identity", "gpu"]) or (name == "words_scale" and other == "0.5"):
                continue
            var problem = refused(with_part(v, name, parse(String(other))))
            tried += 1
            if name not in problem:
                return say(False, String("'", name, "' may be ", other, ", or the error does not name it: ", problem))
    # and what only fails beside the others
    for both in [
        ("file_sizes", "[448]"),  # the experts of the last layer are in the second file
        ("file_sizes", "[447, 312]"),
        ("file_sizes", "[]"),
        ("layers", "2"),
        ("layers", "4"),
        ("dim", "64"),
        ("vocab", "11"),
        ("window", "5000"),
        ("experts", "0"),
        ("experts", "3"),
        ("experts", "257"),
        ("inputs", "[]"),
        ("words_scale", "0"),
        ("weights", "[0, 256]"),
        ("memories", '[{"kind": "all", "type": "bf16", "shape": [2, 0, 2, 16]}]'),
        ("memories", '[{"kind": "some", "type": "bf16", "shape": [2, 0, 2, 16]}]'),
        ("memories", '[{"kind": "fixed", "type": "f32", "shape": [2, 0, 2, 16]}]'),
        ("memories", '[{"kind": "all", "type": "bf16", "shape": [64]}]'),
        ("words", '{"file": 0, "at": 200, "rows": 10, "columns": 32, "kind": 8}'),
        ("words", '{"file": 2, "at": 0, "rows": 10, "columns": 32, "kind": 8}'),
        ("words", '{"file": 0, "at": 0, "rows": 10, "columns": 32, "kind": 99}'),
        ("words", '{"file": 0, "at": 0, "rows": 10, "columns": 33, "kind": 8}'),
        ("words", '{"file": 0, "at": 0, "rows": 10, "columns": 32}'),
        ("expert_forms", '["q4_0"]'),
        ("expert_forms", '["q4_0", "q5_0"]'),
        ("expert_shapes", "[[[2, 18], [1, 18]]]"),
        ("expert_shapes", "[[[2, 18], [1, 18]], [[2, 18]]]"),
        ("expert_shapes", "[[[2, 18], [1, 18]], [[2, 18], [1]]]"),
        ("expert_files", "[[[], []], [[], []], [[], []]]"),
        ("expert_files", "[[[], []], [[], []], [[]]]"),
    ]:
        tried += 1
        if not refused(with_part(v, String(both[0]), parse(String(both[1])))):
            return say(False, String("'", both[0], "' may be ", both[1]))
    var order = with_part(v, "expert_files", Value.of([v["expert_files"][1], v["expert_files"][0], v["expert_files"][2]]))
    for both in [("multipliers", "[3, 5]"), ("sizes", "[3]"), ("sizes", "[3, 4]"), ("end", "null"), ("table", "null")]:
        var pairs = with_part(v["pairs"], String(both[0]), parse(String(both[1])))
        tried += 1
        if not refused(with_part(v, "pairs", pairs^)):
            return say(False, String("in 'pairs', '", both[0], "' may be ", both[1]))
    return say("expert_files" in refused(order), String("what makes no sense is refused: ", tried + 1, " ways"))


def write(path: String, text: String) raises:
    var w = Writer(path)
    w.write(text.as_bytes())


def write(path: String, bytes: Int) raises:
    var w = Writer(path)
    w.write(Span(List[UInt8](length=bytes, fill=0)))


def told(folder: String, path: String) -> String:
    try:
        _ = Prepared(folder, path)
        return ""
    except problem:
        return String(problem)


def in_a_folder(v: Value, folder: String) raises -> Bool:
    """With files: the model's own two parts, and what was prepared."""
    var path = folder + NAME + "1-of-00002.gguf"
    var other = folder + NAME + "2-of-00002.gguf"
    var about = folder + "/model.json"
    var good = told(folder, path).startswith("this model is not prepared yet")

    def note(v: Value) raises {imm}:
        write(about, v.json())

    note(v)
    write(path, 448)
    write(other, 312)
    var right = told(folder, path)
    good = say(good and not right, "the description is read, though it is for a GPU that nobody has" + (": " + right if right else ""))

    note(with_part(v, "version", Value.of(7)))
    var older = told(folder, path)
    note(with_part(v, "chunk", Value.of("many")))
    var senseless = told(folder, path)
    good = say("version" in older and about in senseless and "'chunk'" in senseless and "prepare the model again" in senseless, senseless) and good
    note(v)
    write(folder + MEASURED, '{"working": "much"}')
    var unmeasured = told(folder, path)
    good = say(MEASURED in unmeasured and "'working'" in unmeasured, unmeasured) and good
    remove_file(folder + MEASURED)
    write(other, 50)
    var shorter = told(folder, path)
    good = say(other in shorter and path not in shorter, shorter) and good

    # the experts, whose files can also change after that
    var p = Prepared(v)
    p.paths = [path, other]
    var room = Room(4 * 72)
    var places: List[Int] = [room.address, room.address + 72, room.address + 144, room.address + 216]
    var problem = String()
    try:
        read_experts(p, 0, places)
    except e:
        problem = String(e)
    good = say(other in problem and path not in problem, problem) and good
    write(other, 312)
    read_experts(p, 0, places)
    _ = room^
    for one in [path, other, about]:
        remove_file(one)
    return good


def chunks(v: Value) raises -> Bool:
    var good = True
    for both in [(1, LEAST_CHUNK), (4, LEAST_CHUNK), (255, LEAST_CHUNK), (256, 256), (300, 300), (2048, 2048), (5000, 2048)]:
        var p = Prepared(v)
        good &= p.set_chunk(both[0]) == (both[0] >= LEAST_CHUNK) and p.chunk == both[1]
    return say(good, "too few tokens to read at once become more, and that is said")


def main() raises:
    var v = parse(read_text(String(argv()[1])))
    var good = as_it_stands(v)
    good = missing(v) and good
    good = senseless(v) and good
    good = chunks(v) and good
    var folder = String(argv()[0]) + ".files"
    makedirs(folder, exist_ok=True)
    good = in_a_folder(v, folder) and good
    rmdir(folder)
    if not good:
        exit(1)
