# jax2onnx/converter/value_metadata.py

"""Add the types and shapes that a lowering did not state for its helper nodes.

What is already known comes from JAX, so it is never replaced.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Final, TypeAlias

import onnx_ir as ir

Dimension: TypeAlias = int | ir.SymbolicDim
_UNKNOWN: Final[ir.SymbolicDim] = ir.SymbolicDim(None)

# The results of these operators are Booleans.
_PREDICATES: Final[frozenset[str]] = frozenset(
    {
        "And",
        "Equal",
        "Greater",
        "GreaterOrEqual",
        "IsInf",
        "IsNaN",
        "Less",
        "LessOrEqual",
        "Not",
        "Or",
        "Xor",
    }
)
# The first result has the type of the first operand and the common shape of all.
_BROADCASTING: Final[frozenset[str]] = frozenset(
    {
        "Add",
        "BitwiseAnd",
        "BitwiseOr",
        "BitwiseXor",
        "Div",
        "Max",
        "Mean",
        "Min",
        "Mod",
        "Mul",
        "Pow",
        "Sub",
        "Sum",
    }
)
BROADCASTING_OPERATORS: Final[frozenset[str]] = _BROADCASTING | {
    "And",
    "Equal",
    "Greater",
    "GreaterOrEqual",
    "Less",
    "LessOrEqual",
    "Or",
    "Where",
    "Xor",
}
# The first result has the type and the shape of the first operand.
_SHAPE_PRESERVING: Final[frozenset[str]] = frozenset(
    {
        "Abs",
        "Acos",
        "Acosh",
        "Asin",
        "Asinh",
        "Atan",
        "Atanh",
        "BitwiseNot",
        "Ceil",
        "Clip",
        "Cos",
        "Cosh",
        "CumProd",
        "CumSum",
        "Dropout",
        "Elu",
        "Erf",
        "Exp",
        "Floor",
        "Gelu",
        "HardSigmoid",
        "HardSwish",
        "Identity",
        "LeakyRelu",
        "Log",
        "LogSoftmax",
        "Mish",
        "Neg",
        "PRelu",
        "Reciprocal",
        "Relu",
        "Round",
        "Selu",
        "Sigmoid",
        "Sign",
        "Sin",
        "Sinh",
        "Softmax",
        "Softplus",
        "Softsign",
        "Sqrt",
        "Swish",
        "Tan",
        "Tanh",
    }
)


def _is_known(dimension: Dimension) -> bool:
    return isinstance(dimension, int) or dimension.value is not None


def _common_dimension(dimensions: Iterable[Dimension]) -> Dimension:
    """Return the size of an axis after broadcasting."""
    others = [dimension for dimension in dimensions if dimension != 1]
    if not others:
        return 1
    for dimension in others:
        if isinstance(dimension, int):
            return dimension
    first = others[0]
    same = _is_known(first) and all(dimension == first for dimension in others)
    # Of two symbolic sizes, either one can be 1.
    return first if same else _UNKNOWN


def broadcast_dimensions(shapes: Sequence[ir.Shape | None]) -> list[Dimension] | None:
    """Return the shape after broadcasting ``shapes`` if all of them are known."""
    known = [shape for shape in shapes if shape is not None]
    if len(known) != len(shapes):
        return None
    rank = max(len(shape) for shape in known)
    padded: list[list[Dimension]] = [
        [*[1] * (rank - len(shape)), *shape] for shape in known
    ]
    return [_common_dimension(axis) for axis in zip(*padded)]


def _gather_shape(node: ir.Node) -> list[Dimension] | None:
    data, indices = (
        value.shape if value is not None else None for value in node.inputs
    )
    if data is None or indices is None or len(data) == 0:
        return None
    axis = node.attributes.get_int("axis", 0) % len(data)
    return [*data[:axis], *indices, *data[axis + 1 :]]


def _transposed_shape(node: ir.Node, shape: list[Dimension]) -> list[Dimension]:
    reverse = range(len(shape) - 1, -1, -1)
    return [shape[axis] for axis in node.attributes.get_ints("perm", reverse)]


def _infer(node: ir.Node) -> tuple[ir.TypeProtocol | None, list[Dimension] | None]:
    """Return the type and the shape of the first result, as far as they are known."""
    operands = [value for value in node.inputs if value is not None]
    if node.domain != "" or not operands:
        return None, None
    first = operands[0]
    kind = node.op_type
    same_shape = list(first.shape) if first.shape is not None else None
    if kind in _PREDICATES:
        shape = broadcast_dimensions([value.shape for value in operands])
        return ir.TensorType(ir.DataType.BOOL), shape
    if kind in _BROADCASTING:
        return first.type, broadcast_dimensions([value.shape for value in operands])
    if kind in _SHAPE_PRESERVING:
        return first.type, same_shape
    if kind == "Cast":
        return ir.TensorType(ir.DataType(node.attributes.get_int("to"))), same_shape
    if kind == "CastLike":
        return operands[1].type, same_shape
    if kind == "Where":
        return operands[1].type, broadcast_dimensions(
            [value.shape for value in operands]
        )
    if kind == "Gather":
        return first.type, _gather_shape(node)
    if kind == "Transpose" and same_shape is not None:
        return first.type, _transposed_shape(node, same_shape)
    return None, None


def _complete(value: ir.Value, shape: list[Dimension]) -> None:
    if value.shape is None:
        value.shape = ir.Shape(shape)
    elif len(value.shape) == len(shape):
        merged = [
            known if _is_known(known) else inferred
            for known, inferred in zip(value.shape, shape)
        ]
        if merged != list(value.shape):
            value.shape = ir.Shape(merged)


def complete_value_metadata(graph: ir.Graph) -> None:
    """Give results of common operators the type and the shape that they lack."""
    for node in graph:
        for attribute in node.attributes.values():
            if attribute.type == ir.AttributeType.GRAPH:
                complete_value_metadata(attribute.as_graph())
            elif attribute.type == ir.AttributeType.GRAPHS:
                for body in attribute.as_graphs():
                    complete_value_metadata(body)
        if not node.outputs:
            continue
        result = node.outputs[0]
        value_type, shape = _infer(node)
        if result.type is None and value_type is not None:
            result.type = value_type
        if shape is not None:
            _complete(result, shape)
