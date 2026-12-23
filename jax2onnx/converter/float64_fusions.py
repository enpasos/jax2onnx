# jax2onnx/converter/float64_fusions.py

"""Write float64 patterns in a form that ONNX Runtime can load.

The graph optimizer of ONNX Runtime replaces some patterns by operators of its own,
although it has no float64 kernel for them. The session then cannot be created:

- A matrix product with a transposed operand becomes ``FusedMatMul`` before 1.26.
- ``x * sigmoid(x)`` becomes ``QuickGelu`` before 1.31.

The replacements compute the same values in float64 and match neither pattern.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import onnx_ir as ir

from .work_types import STANDARD_DOMAINS, FreshNames, model_graphs, tensor_dtype

# ONNX Runtime moves a Transpose down through other operators, but not through these.
_KEEPS_TRANSPOSE: Final[frozenset[str]] = frozenset(
    {"MatMul", "Einsum", "Gemm", "Conv", "Reshape", "Gather", "GatherND", "Loop", "If"}
)


def _is_transposed(value: ir.Value | None) -> bool:
    """Whether a ``Transpose`` can end up as the producer of ``value``."""
    pending: list[ir.Value | None] = [value]
    seen: set[ir.Node] = set()
    while pending:
        current = pending.pop()
        node: ir.Node | None = None if current is None else current.producer()
        if node is None or node in seen:
            continue
        if node.op_type == "Transpose":
            return True
        seen.add(node)
        if node.op_type not in _KEEPS_TRANSPOSE:
            pending.extend(node.inputs)
    return False


def _matmul_equation(left: int, right: int) -> str:
    """The Einsum equation of ``MatMul`` for operands of these ranks."""
    batch: str = "abcdefgh"[: max(left, right, 2) - 2]
    rows, columns = ("i" if left > 1 else ""), ("k" if right > 1 else "")
    left_batch: str = batch[len(batch) - max(left - 2, 0) :]
    right_batch: str = batch[len(batch) - max(right - 2, 0) :]
    return f"{left_batch}{rows}j,{right_batch}j{columns}->{batch}{rows}{columns}"


# All equations that replace a ``MatMul``.
MATMUL_EQUATIONS: Final[frozenset[str]] = frozenset(
    _matmul_equation(left, right) for left in range(1, 9) for right in range(1, 9)
)


def _use_einsum(node: ir.Node, names: FreshNames) -> None:
    left, right = node.inputs
    if left is None or right is None or left.shape is None or right.shape is None:
        return
    node.op_type = "Einsum"
    equation: str = _matmul_equation(len(left.shape), len(right.shape))
    node.attributes["equation"] = ir.AttrString("equation", equation)
    if node.name and "MatMul" in node.name:
        node.name = names.fresh(node.name.replace("MatMul", "Einsum"))


def _multiplies_its_input(sigmoid: ir.Node) -> bool:
    argument: ir.Value | None = sigmoid.inputs[0]
    if argument is None:
        return False
    factors: set[ir.Value | None] = {argument}
    scaling: ir.Node | None = argument.producer()
    if scaling is not None and scaling.op_type == "Mul":
        factors.update(scaling.inputs)
    return any(
        use.node.op_type == "Mul" and not factors.isdisjoint(use.node.inputs)
        for use in sigmoid.outputs[0].uses()
    )


def _use_logistic_formula(sigmoid: ir.Node, names: FreshNames) -> None:
    """Replace ``Sigmoid(x)`` by ``1 / (1 + exp(-x))``."""
    graph: ir.Graph | None = sigmoid.graph
    if graph is None:
        return
    result: ir.Value = sigmoid.outputs[0]
    base: str = result.name or "sigmoid"
    one: ir.Value = ir.Value(name=names.fresh(f"{base}_one"))
    one.type = ir.TensorType(ir.DataType.DOUBLE)
    one.shape = ir.Shape(())
    tensor: ir.TensorProtocol = ir.tensor(np.float64(1.0), name=one.name)
    nodes: list[ir.Node] = [
        ir.Node("", "Constant", [], [ir.AttrTensor("value", tensor)], outputs=[one])
    ]
    current: ir.Value | None = sigmoid.inputs[0]
    for op_type, suffix in (
        ("Neg", "negated"),
        ("Exp", "exp"),
        ("Add", "denominator"),
        ("Reciprocal", "value"),
    ):
        output: ir.Value = ir.Value(name=names.fresh(f"{base}_{suffix}"))
        output.type, output.shape = result.type, result.shape
        operands: list[ir.Value | None] = [current]
        if op_type == "Add":
            operands.append(one)
        nodes.append(ir.Node("", op_type, operands, outputs=[output]))
        current = output
    for node in nodes:
        node.name = names.fresh(f"{sigmoid.name or base}_{node.op_type}")
        node.metadata_props.update(sigmoid.metadata_props)
    final: ir.Value = nodes[-1].outputs[0]
    ir.convenience.replace_nodes_and_values(
        graph, sigmoid, [sigmoid], nodes, [result], [final]
    )


def avoid_unsupported_float64_fusions(model: ir.Model) -> None:
    """Rewrite the float64 patterns that ONNX Runtime fuses but cannot run."""
    names: FreshNames = FreshNames(model)
    for graph, _ in model_graphs(model):
        for node in list(graph.all_nodes()):
            if (
                node.domain not in STANDARD_DOMAINS
                or node.op_type not in {"MatMul", "Sigmoid"}
                or tensor_dtype(node.inputs[0]) is not ir.DataType.DOUBLE
            ):
                continue
            if node.op_type == "MatMul":
                if any(_is_transposed(operand) for operand in node.inputs):
                    _use_einsum(node, names)
            elif _multiplies_its_input(node):
                _use_logistic_formula(node, names)
