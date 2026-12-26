# jax2onnx/converter/branch_outputs.py

"""Give every output of an ``If`` branch or a function a value of its own.

ONNX allows a branch to return a value twice. ONNX Runtime passes one buffer per
output to the branch and fills only one of the two. The other output then contains
whatever was in memory. ``Loop`` copies its outputs and has no such problem.

ONNX Runtime cannot load a function that returns one of its inputs.
"""

from __future__ import annotations

import onnx_ir as ir

from .work_types import STANDARD_DOMAINS, FreshNames, attribute_graphs, model_graphs


def copy_output(graph: ir.Graph, index: int, names: FreshNames) -> ir.Value:
    """Let ``graph`` return a copy of the value that is its output ``index``."""
    value: ir.Value = graph.outputs[index]
    copy: ir.Value = ir.Value(
        name=names.fresh(f"{value.name or 'output'}_copy"),
        shape=None if value.shape is None else ir.Shape(value.shape.dims),
        type=value.type,
    )
    node: ir.Node = ir.Node(
        "", "Identity", [value], outputs=[copy], name=names.fresh("Identity")
    )
    graph.append(node)
    graph.outputs[index] = copy
    return copy


def _separate_outputs(branch: ir.Graph, names: FreshNames) -> None:
    seen: set[ir.Value] = set()
    for index, value in enumerate(list(branch.outputs)):
        if value in seen:
            copy_output(branch, index, names)
        seen.add(value)


def separate_outputs(model: ir.Model) -> None:
    """Copy what an ``If`` branch returns twice and a function returns unchanged."""
    names: FreshNames = FreshNames(model)
    for function in model.functions.values():
        for index, value in enumerate(list(function.outputs)):
            if value.is_graph_input():
                copy_output(function.graph, index, names)
    for graph, _ in model_graphs(model):
        for node in list(graph.all_nodes()):
            if node.domain in STANDARD_DOMAINS and node.op_type == "If":
                for branch in attribute_graphs(node):
                    _separate_outputs(branch, names)
