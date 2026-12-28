"""What models/ has written about a model: its sizes, and where everything is."""

from std.os.path import exists

from base.json import *
from base.system import *
from device.nvidia import Gpu
from memory.layers import ALL, Memory
from runtime.weights import block

comptime MEASURED = "/measured.json"
comptime VERSION = 8  # of the prepared files: format/shared.json


struct Tensor(Copyable, Movable):
    """A matrix in the model's own file."""

    var file: Int  # which part of a split model has it
    var place: Int  # its first byte
    var rows: Int
    var columns: Int
    var kind: Int  # GGUF's number of the form of its weights

    def __init__(out self, v: Value) raises:
        self.file = v["file"].number
        self.place = v["at"].number
        self.rows = v["rows"].number
        self.columns = v["columns"].number
        self.kind = v["kind"].number

    def row_blocks(self) raises -> Int:
        return self.columns // block(self.kind)[0]

    def row_bytes(self) raises -> Int:
        return self.row_blocks() * block(self.kind)[1]


struct Pairs(Copyable, Movable):
    """A large table on disk that gives extra numbers for every token's last two and last three tokens (Qwen4)."""

    var table: Tensor
    var multipliers: List[Int]
    var firsts: List[Int]
    var sizes: List[Int]
    var end: Int

    def __init__(out self, v: Value) raises:
        self.table = Tensor(v["table"])
        self.multipliers = numbers_of(v["multipliers"])
        self.firsts = numbers_of(v["firsts"])
        self.sizes = numbers_of(v["sizes"])
        self.end = v["end"].number

    def beside(self) -> Int:
        return len(self.firsts) * self.table.columns


def texts_of(v: Value) raises -> List[String]:
    return [one.text for one in v.items[]]


def digits5(n: Int) -> String:
    var s = String(n)
    var pad = String()
    for _ in range(5 - s.byte_length()):
        pad += "0"
    return pad + s


def parts_of(path: String, count: Int) raises -> List[String]:
    """All files of a model, of which `path` is the first: NAME-00001-of-00003.gguf and so on."""
    if count <= 1:
        return [path]
    var suffix = "-00001-of-" + digits5(count) + ".gguf"
    if not path.endswith(suffix):
        raise Error(path, " does not end with ", suffix)
    var prefix = String(path.removesuffix(suffix))
    var out = List[String]()
    for i in range(1, count + 1):
        out.append(prefix + "-" + digits5(i) + "-of-" + digits5(count) + ".gguf")
    return out^


def hash_of(text: String) -> Int:
    """The same number for the same text only (FNV-1a)."""
    var h = UInt64(14695981039346656037)
    for b in text.as_bytes():
        h = (h ^ UInt64(b)) * 1099511628211
    return Int(h >> 1)


struct Prepared(Movable):
    var folder: String
    var identity: Int  # another one if what the model computes, or how it is kept, may be another: old conversations do not fit then
    var paths: List[String]  # the model's own file, or its parts
    var chunk: Int  # the most tokens read at once
    var layers: Int
    var dim: Int
    var beside: Int  # extra numbers handed in beside a token's row of the word table
    var vocab: Int
    var experts: Int
    var window: Int
    var memories: List[Memory]  # first one for each layer
    var working: Int  # bytes of VRAM for each token that is read at once, as measured (runtime/measuring.mojo); 0 if that is still to do
    var words: Tensor
    var words_scale: Float32
    var pairs: Optional[Pairs]
    var inputs: List[String]  # what the graph is given, in its order (runtime/runner.mojo)
    var first_with_experts: Int  # the layer
    var expert_forms: List[String]  # for each layer that has experts: as the kernels read them
    var expert_shapes: List[List[List[Int]]]  # for each layer that has experts: an expert's two matrices, in bytes
    var expert_files: List[List[List[Tensor]]]  # for each layer that has experts, and matrix: what lies one above the other
    var weight_names: List[String]
    var weight_places: List[Int]  # in weights.bin
    var weight_bytes: Int

    def __init__(out self, var folder: String, var path: String) raises:
        var text: String
        try:
            text = read_text(folder + "/model.json")
        except problem:
            raise Error("this model is not prepared yet: ", problem)
        var v: Value
        try:
            v = parse(text)
        except problem:
            raise Error(folder, "/model.json is broken, prepare the model again: ", problem)
        if v["version"].number != VERSION:
            raise Error("the model was prepared by another version of the engine: prepare it again")
        if v["gpu"].text != Gpu().kind():
            raise Error("the model was prepared for another GPU, ", v["gpu"].text, ": prepare it again")
        self.identity = hash_of(v["identity"].text)
        var file_sizes = numbers_of(v["file_sizes"])
        var paths = parts_of(path, len(file_sizes))
        for i in range(len(file_sizes)):
            if File(paths[i]).size() != file_sizes[i]:
                raise Error(paths[i], " is not the file that was prepared: prepare it again")
        self.chunk = v["chunk"].number
        self.layers = v["layers"].number
        self.dim = v["dim"].number
        self.vocab = v["vocab"].number
        self.experts = v["experts"].number
        self.window = v["window"].number
        self.memories = List[Memory]()
        for m in v["memories"].items[]:
            self.memories.append(Memory(m["kind"].text, m["type"].text, numbers_of(m["shape"])))
        self.expert_shapes = List[List[List[Int]]]()
        self.expert_files = List[List[List[Tensor]]]()
        for l in range(self.layers):
            var both = List[List[Tensor]]()
            for part in range(2):
                var files = List[Tensor]()
                var names = v["expert_files"][l][part]
                for i in range(len(names)):
                    files.append(Tensor(names[i]))
                both.append(files^)
            if len(both[0]):
                self.expert_files.append(both^)
        for both in v["expert_shapes"].items[]:
            self.expert_shapes.append([numbers_of(both[0]), numbers_of(both[1])])
        self.inputs = texts_of(v["inputs"])
        self.expert_forms = texts_of(v["expert_forms"])
        self.first_with_experts = self.layers - len(self.expert_forms)
        self.working = 0
        if exists(folder + MEASURED):
            self.working = parse(read_text(folder + MEASURED))["working"].number
        self.words = Tensor(v["words"])
        self.words_scale = Float32(v["words_scale"].as_float())
        if v["pairs"].kind == OBJECT:
            var p = Pairs(v["pairs"])
            self.beside = p.beside()
            self.pairs = p^
        else:
            self.beside = 0
            self.pairs = None
        self.weight_names = v["weights"].keys[].copy()
        self.weight_places = numbers_of(v["weights"])
        self.weight_bytes = v["weight_bytes"].number
        self.folder = folder^
        self.paths = paths^

    def row_width(self) -> Int:
        return self.dim + self.beside

    def expert_bytes(self, l: Int, part: Int) -> Int:
        """Bytes of one of the two matrices of an expert, in the l-th layer that has experts."""
        return self.expert_shapes[l][part][0] * self.expert_shapes[l][part][1]

    def slot_bytes(self) -> Int:
        """Bytes of one expert in every layer."""
        var out = 0
        for l in range(len(self.expert_shapes)):
            out += self.expert_bytes(l, 0) + self.expert_bytes(l, 1)
        return out

    def set_length(mut self, length: Int):
        """How many tokens a conversation can have."""
        for m in range(len(self.memories)):
            if self.memories[m].kind == ALL:
                self.memories[m].shape[1] = length

    def memory_bytes(self) -> Int:
        var out = 0
        for m in self.memories:
            out += m.size()
        return out
