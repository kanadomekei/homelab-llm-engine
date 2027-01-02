"""What models/ has written about a model: its sizes, and where everything is. It is read and judged here without asking the GPU, and what makes
no sense is an error before anything is built on it (tests/engine/test_prepared.mojo)."""

from std.os.path import exists

from base.json import *
from base.system import *
from plan.shapes import Memory
from shared.agreed import ALL, VERSION, WINDOW
from shared.cache_state import MAX_EXPERTS
from shared.forms import bytes_of_16, form_of

comptime MEASURED = "/measured.json"
comptime LEAST_CHUNK = 256  # see `Prepared.set_chunk`


def sensible(good: Bool, name: String) raises:
    if not good:
        raise Error("its '", name, "' makes no sense")


def whole(v: Value, name: String, least: Int = 0, most: Int = Int.max) raises -> Int:
    var one = v[name]
    sensible(one.kind == Kind.INT and least <= one.number <= most, name)
    return one.number


def wholes(v: Value, name: String, least: Int = 0) raises -> List[Int]:
    """The numbers in a list or an object, which is called `name`."""
    sensible(v.kind.holds(), name)
    for one in v.items[]:
        sensible(one.kind == Kind.INT and one.number >= least, name)
    return numbers_of(v)


def texts(v: Value, name: String) raises -> List[String]:
    var all = v[name]
    sensible(all.kind == Kind.LIST, name)
    for one in all.items[]:
        sensible(one.kind == Kind.TEXT and one.true(), name)
    return [one.text for one in all.items[]]


def word(v: Value, name: String) raises -> String:
    var one = v[name]
    sensible(one.kind == Kind.TEXT and one.true(), name)
    return one.text


struct Tensor(Copyable, Movable):
    """A matrix in the model's own file."""

    var file: Int  # which part of a split model has it
    var place: Int  # its first byte
    var rows: Int
    var columns: Int
    var kind: Int  # GGUF's number of the form of its weights

    def __init__(out self, v: Value, name: String, file_sizes: List[Int]) raises:
        """`name`: under which it stands there."""
        try:
            self.file = whole(v, "file", most=len(file_sizes) - 1)
            self.place = whole(v, "at")
            self.rows = whole(v, "rows", 1)
            self.columns = whole(v, "columns", 1)
            self.kind = whole(v, "kind")
            sensible(self.columns % form_of(self.kind).weights == 0, "columns")
            if self.place + self.rows * self.row_bytes() > file_sizes[self.file]:
                raise Error("it is not in the file")
        except problem:
            raise Error("'", name, "': ", problem)

    def row_blocks(self) raises -> Int:
        return self.columns // form_of(self.kind).weights

    def row_bytes(self) raises -> Int:
        return self.row_blocks() * form_of(self.kind).bytes


struct Pairs(Copyable, Movable):
    """A large table on disk that gives extra numbers for every token's last two and last three tokens (Qwen4)."""

    var table: Tensor
    var multipliers: List[Int]
    var firsts: List[Int]
    var sizes: List[Int]
    var end: Int

    def __init__(out self, v: Value, file_sizes: List[Int]) raises:
        self.table = Tensor(v["table"], "table", file_sizes)
        self.multipliers = wholes(v["multipliers"], "multipliers")
        self.firsts = wholes(v["firsts"], "firsts")
        self.sizes = wholes(v["sizes"], "sizes", 1)
        self.end = whole(v, "end")
        sensible(len(self.multipliers) == 3, "multipliers")
        sensible(len(self.sizes) == len(self.firsts) and len(self.sizes) % 2 == 0, "sizes")
        for i in range(len(self.sizes)):
            sensible(self.firsts[i] + self.sizes[i] <= self.table.rows, "sizes")

    def beside(self) -> Int:
        return len(self.firsts) * self.table.columns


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
    var file_sizes: List[Int]  # of these
    var gpu: String  # the kind that the graph was compiled for, as `Gpu.kind` says it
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
        """What stands in `folder` about the model in the file `path`. Whether that is for this PC's GPU, `Engine` looks."""
        var text: String
        try:
            text = read_text(folder + "/model.json")
        except problem:
            raise Error("this model is not prepared yet: ", problem)
        try:
            var v = parse(text)
            if v["version"].number != VERSION:
                raise Error("it is for another version of the engine")
            self = Self(v)
        except problem:
            raise Error(folder, "/model.json cannot be used, prepare the model again: ", problem)
        self.paths = parts_of(path, len(self.file_sizes))
        for i in range(len(self.paths)):
            if File(self.paths[i]).size() != self.file_sizes[i]:
                raise Error(self.paths[i], " is not the file that was prepared: prepare it again")
        if exists(folder + MEASURED):
            try:
                self.working = whole(parse(read_text(folder + MEASURED)), "working", 1)
            except problem:
                raise Error(folder, MEASURED, " cannot be used, prepare the model again: ", problem)
        self.folder = folder^

    def __init__(out self, v: Value) raises:
        """From what stands in model.json (models/saving/about.py)."""
        self.folder = ""
        self.paths = List[String]()
        self.working = 0
        self.identity = hash_of(word(v, "identity"))
        self.gpu = word(v, "gpu")
        self.file_sizes = wholes(v["file_sizes"], "file_sizes", 1)
        sensible(len(self.file_sizes) > 0, "file_sizes")
        self.chunk = whole(v, "chunk", 1)
        self.layers = whole(v, "layers", 1)
        self.dim = whole(v, "dim", 1)
        self.vocab = whole(v, "vocab", 1)
        self.experts = whole(v, "experts", most=MAX_EXPERTS)
        self.window = whole(v, "window")
        self.inputs = texts(v, "inputs")
        sensible(len(self.inputs) > 0, "inputs")

        self.memories = List[Memory]()
        sensible(v["memories"].kind == Kind.LIST, "memories")
        for m in v["memories"].items[]:
            sensible(m.kind == Kind.OBJECT and m["shape"].kind == Kind.LIST, "memories")
            var shape = wholes(m["shape"], "memories")
            var one = Memory(word(m, "kind"), word(m, "type"), shape.copy())
            if one.fixed():
                sensible(len(shape) == 1 and shape[0] > 0, "memories")
            else:
                sensible(len(shape) == 4 and shape[0] == 2 and shape[2] > 0 and shape[3] > 0, "memories")
                sensible(one.kind != WINDOW or 0 < self.window <= shape[1], "memories")
            self.memories.append(one^)
        sensible(len(self.memories) >= self.layers, "memories")

        self.words = Tensor(v["words"], "words", self.file_sizes)
        sensible(self.words.rows >= self.vocab and self.words.columns == self.dim, "words")
        var scale = v["words_scale"]
        sensible(scale.kind == Kind.REAL or scale.kind == Kind.INT, "words_scale")
        self.words_scale = Float32(scale.as_float())
        sensible(0 < self.words_scale < Float32.max_finite, "words_scale")
        var pairs = v["pairs"]
        sensible(pairs.kind == Kind.OBJECT or pairs.kind == Kind.NONE, "pairs")
        try:
            self.pairs = Pairs(pairs, self.file_sizes) if pairs.kind == Kind.OBJECT else Optional[Pairs]()
        except problem:
            raise Error("'pairs': ", problem)
        self.beside = self.pairs.value().beside() if self.pairs else 0

        self.expert_files = List[List[List[Tensor]]]()
        var files = v["expert_files"]
        sensible(len(files) == self.layers, "expert_files")
        for layer in files.items[]:
            sensible(len(layer) == 2, "expert_files")
            var both = List[List[Tensor]]()
            for part in layer.items[]:
                both.append([Tensor(t, "expert_files", self.file_sizes) for t in part.items[]])
                for t in both[len(both) - 1]:
                    sensible(self.experts > 0 and t.rows % self.experts == 0, "expert_files")
            sensible((len(both[0]) > 0) == (len(both[1]) > 0), "expert_files")
            if len(both[0]):
                self.expert_files.append(both^)
            else:  # only the first layers can be without
                sensible(len(self.expert_files) == 0, "expert_files")
        sensible((len(self.expert_files) > 0) == (self.experts > 0), "experts")
        self.first_with_experts = self.layers - len(self.expert_files)
        self.expert_forms = texts(v, "expert_forms")
        sensible(len(self.expert_forms) == len(self.expert_files), "expert_forms")
        for form in self.expert_forms:
            sensible(bytes_of_16(form) > 0, "expert_forms")
        self.expert_shapes = List[List[List[Int]]]()
        for both in v["expert_shapes"].items[]:
            sensible(len(both) == 2 and len(both[0]) == 2 and len(both[1]) == 2, "expert_shapes")
            self.expert_shapes.append([wholes(both[0], "expert_shapes", 1), wholes(both[1], "expert_shapes", 1)])
        sensible(len(self.expert_shapes) == len(self.expert_files), "expert_shapes")

        sensible(v["weights"].kind == Kind.OBJECT, "weights")
        self.weight_names = v["weights"].keys[].copy()
        self.weight_places = wholes(v["weights"], "weights")
        self.weight_bytes = whole(v, "weight_bytes", 1)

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

    def set_chunk(mut self, most: Int) -> Bool:
        """Reads no more tokens at once than `most`. False if that is too few, and it is LEAST_CHUNK.

        The engine plans the GPU's memory for a step with so many bytes for each of these tokens (`working`). But the recorded steps for 1, 2, 4
        and 8 tokens stay there as well, each with all its logits: 13 to 24 MB. With less than about 120 tokens the plan would not even cover
        those."""
        self.chunk = min(max(most, LEAST_CHUNK), self.chunk)
        return most >= self.chunk

    def set_length(mut self, length: Int):
        """How many tokens a conversation can have."""
        for m in range(len(self.memories)):
            if self.memories[m].kind == ALL:
                self.memories[m].shape[1] = length
