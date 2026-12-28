"""What a family of models gives, so that a GGUF file of it becomes a graph.

A family has a `Config` with its sizes, its layers (`stack`), and its name for every weight (`weights`).
"""

from max import functional as F
from max.driver import Accelerator
from max.engine import InferenceSession
from max.tensor import default_device, default_dtype
from max.tensor.sharding import DeviceMesh

from models.gguf.file import GGUF
from models.graph.operations import F32, KERNELS
from models.graph.sizes import Sizes, expert_forms
from models.graph.whole import Whole, step_inputs


class Definition:
    """One model, put together from a GGUF file. A family's class says how."""

    Config = Sizes

    def __init__(self, path, layers=None, fp8_kv=False):
        """Reads the sizes, of the whole model or only of its first `layers`, and opens the GPU."""
        self.file = GGUF(path)
        self.c = self.Config(self.file, layers)
        self.c.fp8_kv = fp8_kv
        self.c.forms = expert_forms(self.file, self.c, self.expert_files)
        self.device = Accelerator()
        self.session = InferenceSession(devices=[self.device])

    # What a family gives

    def stack(self):
        """The layers, as a `Stack`."""
        raise NotImplementedError

    def weights(self):
        """All weights except the experts and the word table, by the names that `stack` gives them."""
        raise NotImplementedError

    def expert_files(self, l):
        """The file's names of layer l's two expert matrices; the tensors of one matrix go one above the other. None in a layer without."""
        if l < self.c.without:
            return [], []
        name = "blk.{}.ffn_{}_exps.weight".format
        return [name(l, "gate"), name(l, "up")], [name(l, "down")]

    def pairs(self, tensor):
        """How the engine finds the numbers that come with every token (`beside`), if there are any. `tensor` says where one is."""
        return None

    # The same for all

    def whole(self):
        mesh = DeviceMesh((self.device,), (1,), ("tp",))  # the GPU, as MAX's parts want it
        with F.lazy(), default_dtype(F32), default_device(mesh):
            return Whole(self.stack(), self.c)

    def traced(self, whole=None):
        """The graph. Its weights have names in it, and no numbers."""
        return (whole or self.whole()).trace(*step_inputs(self.c).values(), custom_extensions=KERNELS)
