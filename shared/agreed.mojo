"""Made by `pixi run agree` from the files in format/, which say what all this is. Change it there."""

comptime VERSION = 8  # of prepared models
comptime ENGINE_SETTINGS = ["data", "prepared", "measure", "length", "vram", "keep", "disk", "spec", "chunk"]
comptime ALL = "all"  # a kind of memory
comptime WINDOW = "window"  # a kind of memory
comptime FIXED = "fixed"  # a kind of memory
comptime DELTA_HEADS = 32
comptime DELTA_KEYS = 16
comptime DELTA_HEAD = 128
comptime CACHE_STATE = 1544  # numbers for each layer


def bytes_of_16(form: StringSpan) -> Int:
    """Of 16 weights with their scales, in a form that the kernels read. 0 if they do not know it."""
    if form == "q4_0":
        return 9
    if form == "mxfp4":
        return 9
    if form == "q4_k":
        return 9
    if form == "nvfp4":
        return 9
    if form == "q8_0":
        return 17
    return 0


struct Form(TrivialRegisterPassable):
    """A form of weights in GGUF files: how many are in a block, its bytes, and the form that the kernels get them in."""

    var weights: Int
    var bytes: Int
    var read_as: StaticString

    def __init__(out self, weights: Int, bytes: Int, read_as: StaticString):
        self.weights = weights
        self.bytes = bytes
        self.read_as = read_as


def form_of(kind: Int) raises -> Form:
    """By GGUF's number."""
    if kind == 2:
        return Form(32, 18, "q4_0")
    if kind == 8:
        return Form(32, 34, "q8_0")
    if kind == 12:
        return Form(256, 144, "q4_k")
    if kind == 13:
        return Form(256, 176, "q8_0")
    if kind == 14:
        return Form(256, 210, "q8_0")
    if kind == 20:
        return Form(32, 18, "q8_0")
    if kind == 39:
        return Form(32, 17, "mxfp4")
    if kind == 40:
        return Form(64, 36, "nvfp4")
    raise Error("weights of GGUF type ", kind, " are not known here")
