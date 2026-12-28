"""Compiles a model and saves the graph, for which MAX's Python library has no public way."""

from max.engine import InferenceSession


def save_graph(definition, weights, out):
    """Compiles the model, which needs its weights in VRAM once. Empties `weights`."""
    compiled, usual = [], InferenceSession.compile

    def compile(self, *a, **k):  # a module does not hand out what it compiled: catch it on its way
        compiled.append(usual(self, *a, **k))
        return compiled[-1]

    InferenceSession.compile = compile
    try:
        definition.compile(weights)
    finally:
        InferenceSession.compile = usual
    compiled[-1].export_mef(out)
