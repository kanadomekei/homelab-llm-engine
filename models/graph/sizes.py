"""A model's sizes, from its file, and in which forms its weights are."""

from models.agreed import AGREED, FAMILIES, FORMS


class Sizes:
    """A model's sizes. A family's `Config` adds its own, and `memories` (memories.py): first one for each layer."""

    kind = None  # general.architecture, which all names in the file begin with
    window = 0  # so many tokens the layers with a window see
    without = 0  # so many layers at the beginning have no experts
    beside = 0  # numbers that come with every token, after its row of the word table
    words_scale = 1  # what the word table's rows are multiplied by
    forms = {}  # that of the experts' weights in each layer that has some, as the kernels read it (`expert_forms`)
    fp8_kv = False  # conversations are kept in 8 bits (e4m3fn), which takes half the VRAM

    def __init__(self, f, layers=None):
        """`layers`: only the first ones of the model."""
        assert f.meta["general.architecture"] == self.kind
        m = self.m = lambda k: f.meta[f"{self.kind}.{k}"]
        self.layers = layers or m("block_count")
        self.dim = m("embedding_length")
        self.vocab = len(f.meta["tokenizer.ggml.tokens"])
        self.eps = m("attention.layer_norm_rms_epsilon")
        self.heads = m("attention.head_count")
        self.experts = f.meta.get(f"{self.kind}.expert_count", 0)
        if self.experts:
            self.k = m("expert_used_count")  # by each token
            self.ffn = m("expert_feed_forward_length")
        else:
            self.without = self.layers
            if not FAMILIES[self.kind].get("without_experts"):
                raise SystemExit(
                    f"this model has no experts: for {self.kind} there is no definition without them yet"
                )

    @property
    def with_experts(self):
        """The layers that have some."""
        return range(self.without, self.layers)


def expert_forms(f, c, files):
    """The form in which the kernels read the experts of each layer. It follows from the file's, if the family's layers can work with
    that: some forms come with numbers beside the weights, for which the layers must have a place. `files`: `Definition.expert_files`."""
    usable = FAMILIES[c.kind]["experts"]
    out = {}
    for l in c.with_experts:
        kinds = {f.kind(n) for names in files(l) for n in names}
        read = {FORMS[kind].get("experts") for kind in kinds}
        if len(read) != 1 or not read <= set(usable):
            raise SystemExit(
                f"the experts of layer {l} are in {' and '.join(sorted(kinds))}. {c.kind} can have them in one of: "
                + ", ".join(k for k, form in FORMS.items() if form.get("experts") in usable)
            )
        out[l] = read.pop()
    return out


def packed(rows, columns, form="q4_0"):
    """The shape of a matrix with its scales, in bytes."""
    return [rows, columns * AGREED["kernel_forms"][form] // 16]


def expert_shapes(c, l):
    """The two matrices of an expert of layer l: gate above up, and down."""
    return packed(2 * c.ffn, c.dim, c.forms[l]), packed(c.dim, c.ffn, c.forms[l])
