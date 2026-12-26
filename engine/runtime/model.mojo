"""What models/ has written about a model: its sizes, and where everything is."""

from base.json import *
from base.system import *
from runtime.weights import block, packed_size

comptime VERSION = 3  # of the prepared files; the same as in models/__main__.py and server/src/prepared.rs
comptime NUMBER = 4  # bytes of a float32, and of an Int32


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


struct Memory(Copyable, Movable):
    """What one layer remembers of a conversation: keys and values [2, positions, heads, numbers of a head] in bfloat16 or float8_e4m3fn,
    or a fixed number of float32 for linear attention."""

    var shape: List[Int]
    var bytes: Int  # bytes per element for KV cache (2 for BF16, 1 for FP8)

    def __init__(out self, var shape: List[Int], bytes: Int = 2):
        self.shape = shape^
        self.bytes = bytes

    def fixed(self) -> Bool:
        return len(self.shape) == 1

    def positions(self) -> Int:
        return self.shape[1]

    def row(self) -> Int:
        """Bytes of one position's keys, and of its values."""
        return self.shape[2] * self.shape[3] * self.bytes

    def size(self) -> Int:
        return self.shape[0] * NUMBER if self.fixed() else 2 * self.positions() * self.row()


def numbers_of(v: Value) -> List[Int]:
    var out = List[Int]()
    for i in range(len(v)):
        out.append(v[i].number)
    return out^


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


struct Model(Movable):
    var folder: String
    var identity: Int  # another one after another preparation: what was computed before does not fit then
    var paths: List[String]  # the model's own file, or its parts
    var chunk: Int  # the most tokens read at once
    var layers: Int
    var dim: Int
    var beside: Int  # extra numbers handed in beside a token's row of the word table
    var vocab: Int
    var experts: Int
    var window: Int
    var near: List[Bool]  # which memories see only the last `window` tokens, or have a fixed size
    var memories: List[Memory]
    var working: Int  # bytes of VRAM for each token that is read at once
    var words: Tensor
    var words_scale: Float32
    var pairs: Optional[Pairs]
    var expert_shapes: List[List[Int]]  # an expert's two matrices, in bytes
    var expert_files: List[List[List[Tensor]]]  # for each layer that has experts, and matrix: what lies one above the other
    var weight_names: List[String]
    var weight_places: List[Int]  # in weights.bin
    var weight_bytes: Int
    var tokens: Value  # what the tokenizer needs

    def __init__(out self, var folder: String, var path: String) raises:
        var v: Value
        try:
            var text = read_text(folder + "/model.json")
            self.identity = hash_of(text)
            v = parse(text)
        except:
            raise Error("this model is not prepared yet: there is no ", folder, "/model.json")
        if v["version"].number != VERSION:
            raise Error("the model was prepared by another version of the engine: prepare it again")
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
        var fp8_kv = v["fp8_kv"].true()
        self.near = List[Bool]()
        self.memories = List[Memory]()
        for m in range(len(v["memories"])):
            self.near.append(v["near"][m].true())
            self.memories.append(Memory(numbers_of(v["memories"][m]), 1 if fp8_kv and m < self.layers else 2))
        self.expert_shapes = List[List[Int]]()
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
        for part in range(2):
            self.expert_shapes.append(numbers_of(v["expert_shapes"][part]))
        self.working = v["working"].number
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
        self.tokens = v["tokens"]
        self.folder = folder^
        self.paths = paths^

    def row_width(self) -> Int:
        return self.dim + self.beside

    def expert_bytes(self, part: Int) -> Int:
        """Bytes of one of an expert's two matrices."""
        return self.expert_shapes[part][0] * self.expert_shapes[part][1]

    def set_length(mut self, length: Int):
        """How many tokens a conversation can have."""
        for m in range(len(self.memories)):
            if not self.memories[m].fixed() and self.memories[m].positions() == 0:
                self.memories[m].shape[1] = length

    def memory_bytes(self) -> Int:
        var out = 0
        for m in self.memories:
            out += m.size()
        return out
