"""Compiles a model's graph for the engine."""

import re

from models.graph.operations import KERNELS


def save_graph(definition, path):
    """The compiled graph as a file. Nothing of this needs the weights: the engine hands them over by their names.

    Returns the names of the weights, and of the operations of ours that are in it.
    """
    whole = definition.whole()
    names = {name for name, _ in whole.parameters}
    traced = definition.traced(whole)
    definition.session.compile(traced.graph, custom_extensions=KERNELS).export_mef(path)
    return names, set(re.findall(r'mo\.custom[^\n]*?symbol = "([^"]+)"', str(traced)))
