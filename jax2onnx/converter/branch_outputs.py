# jax2onnx/converter/branch_outputs.py

"""Give every output of an ``If`` branch a value of its own.

ONNX allows a branch to return a value twice. ONNX Runtime passes one buffer per
output to the branch and fills only one of the two. The other output then contains
whatever was in memory. ``Loop`` copies its outputs and has no such problem.
"""

from __future__ import annotations

import onnx_ir as ir

from .work_types import STANDARD_DOMAINS, FreshNames, attribute_graphs, model_graphs


def _separate_outputs(branch: ir.Graph, names: FreshNames) -> None:
    seen: set[ir.Value] = set()
    for index, value in enumerate(branch.outputs):
        if value not in seen:
            seen.add(value)
            continue
        copy: ir.Value = ir.Value(
            name=names.fresh(f"{value.name or 'output'}_copy"),
            shape=None if value.shape is None else ir.Shape(value.shape.dims),
            type=value.type,
        )
        node: ir.Node = ir.Node(
            "", "Identity", [value], outputs=[copy], name=names.fresh("Identity")
        )
        branch.append(node)
        branch.outputs[index] = copy


def separate_branch_outputs(model: ir.Model) -> None:
    """Copy the values that a branch of an ``If`` returns more than once."""
    names: FreshNames = FreshNames(model)
    for graph, _ in model_graphs(model):
        for node in list(graph.all_nodes()):
            if node.domain in STANDARD_DOMAINS and node.op_type == "If":
                for branch in attribute_graphs(node):
                    _separate_outputs(branch, names)
