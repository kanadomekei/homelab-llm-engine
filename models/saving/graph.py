"""Compiles a model's graph for the engine."""

import re

from models.graph.operations import KERNELS


def operations_in(graph):
    """The names of the operations in kernels/ that are in it."""
    found = set(re.findall(r'\[symbol = "([^"]+)"', str(graph.module.mlir_module)))
    if not found:  # no model is without them, so MAX writes them in another way now
        raise SystemExit("the graph does not say which of our operations are in it (models/saving/graph.py)")
    return found


def save_graph(definition, graph, path):
    """The compiled graph as a file. Nothing of this needs the weights: the engine hands them over by their names."""
    definition.session.compile(graph, custom_extensions=KERNELS).export_mef(path)
