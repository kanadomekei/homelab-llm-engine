"""What models/ has written about a model: its sizes, and where everything is."""

from json import *
from system import *
from weights import block, packed_size

comptime VERSION = 1  # of the prepared files; the same as in models/__main__.py
comptime NUMBER = 4  # bytes of a float32, and of an Int32


struct Tensor(Copyable, Movable):
    """A matrix in the model's own file."""

    var place: Int  # its first byte
    var rows: Int
    var columns: Int
    var kind: Int  # GGUF's number of the form of its weights

    def __init__(out self, v: Value) raises:
        self.place = v["at"].number
        self.rows = v["rows"].number
        self.columns = v["columns"].number
        self.kind = v["kind"].number

    def row_blocks(self) raises -> Int:
        return self.columns // block(self.kind)[0]

    def row_bytes(self) raises -> Int:
        return self.row_blocks() * block(self.kind)[1]


struct Memory(Copyable, Movable):
    """What one layer remembers of a conversation: keys and values [2, positions, heads, numbers of a head] in bfloat16, or a fixed
    number of float32 for linear attention."""

    var shape: List[Int]

    def __init__(out self, var shape: List[Int]):
        self.shape = shape^

    def fixed(self) -> Bool:
        return len(self.shape) == 1

    def positions(self) -> Int:
        return self.shape[1]

    def row(self) -> Int:
        """Bytes of one position's keys, and of its values."""
        return self.shape[2] * self.shape[3] * 2

    def size(self) -> Int:
        return self.shape[0] * NUMBER if self.fixed() else 2 * self.positions() * self.row()


def numbers_of(v: Value) -> List[Int]:
    var out = List[Int]()
    for i in range(len(v)):
        out.append(v[i].number)
    return out^


struct Model(Movable):
    var folder: String
    var path: String  # the model's own file
    var chunk: Int  # the most tokens read at once
    var layers: Int
    var dim: Int
    var vocab: Int
    var experts: Int
    var window: Int
    var near: List[Bool]  # which layers see only the last `window` tokens, or have a memory of fixed size
    var memories: List[Memory]
    var working: Int  # bytes of VRAM for each token that is read at once
    var words: Tensor
    var words_scale: Float32
    var expert_shapes: List[List[Int]]  # an expert's two matrices, in bytes
    var expert_files: List[List[List[Tensor]]]  # for each layer that has experts, and matrix: what lies one above the other
    var weight_names: List[String]
    var weight_places: List[Int]  # in weights.bin
    var weight_bytes: Int
    var tokens: Value  # what the tokenizer needs

    def __init__(out self, var folder: String, var path: String) raises:
        var v: Value
        try:
            v = parse(read_text(folder + "/model.json"))
        except:
            raise Error("this model is not prepared yet: there is no ", folder, "/model.json")
        if v["version"].number != VERSION:
            raise Error("the model was prepared by another version of the engine: prepare it again")
        if File(path).size() != v["file_size"].number:
            raise Error(path, " is not the file that was prepared: prepare it again")
        self.chunk = v["chunk"].number
        self.layers = v["layers"].number
        self.dim = v["dim"].number
        self.vocab = v["vocab"].number
        self.experts = v["experts"].number
        self.window = v["window"].number
        self.near = List[Bool]()
        self.memories = List[Memory]()
        self.expert_shapes = List[List[Int]]()
        self.expert_files = List[List[List[Tensor]]]()
        for l in range(self.layers):
            self.near.append(v["near"][l].true())
            self.memories.append(Memory(numbers_of(v["memories"][l])))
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
        self.weight_names = v["weights"].keys[].copy()
        self.weight_places = numbers_of(v["weights"])
        self.weight_bytes = v["weight_bytes"].number
        self.tokens = v["tokens"]
        self.folder = folder^
        self.path = path^

    def expert_bytes(self, part: Int) -> Int:
        """Bytes of one of an expert's two matrices."""
        return self.expert_shapes[part][0] * self.expert_shapes[part][1]

    def set_length(mut self, length: Int):
        """How many tokens a conversation can have."""
        for l in range(self.layers):
            if not self.memories[l].fixed() and self.memories[l].positions() == 0:
                self.memories[l].shape[1] = length

    def memory_bytes(self) -> Int:
        var out = 0
        for m in self.memories:
            out += m.size()
        return out
