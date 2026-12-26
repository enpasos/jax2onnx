# jax2onnx/converter/known_shapes.py

"""Calculate no shape and copy no array that the model does not need.

A lowering reads the size of a symbolic axis from an input and joins it with the
other sizes. ONNX has shorter forms: ``Reshape`` copies the size of an input axis
for 0 and calculates one size for -1, and ``Expand`` keeps the size of an axis for
1. The nodes that read the sizes are then unused.

Elementwise operators broadcast their inputs, so an ``Expand`` before them often has
no effect other than a copy.

The shape of an array without elements says everything about it.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
import onnx_ir as ir

from .value_metadata import BROADCASTING_OPERATORS, broadcast_dimensions
from .work_types import FreshNames, STANDARD_DOMAINS, model_graphs

# The number or the name of each size, or None for a size without a name.
Sizes: TypeAlias = list[int | str | None]

# ONNX Runtime before 1.27 removes these operators if an operand is a constant without
# elements, as if it were 0 or 1. The result then has the shape of the other operand,
# or the model does not load.
_REMOVED_BESIDE_EMPTY_CONSTANTS: frozenset[str] = frozenset(
    {"Add", "Sub", "Mul", "Div"}
)


def _sizes(value: ir.Value | None) -> Sizes | None:
    if value is None or value.shape is None:
        return None
    return [
        size.value if isinstance(size, ir.SymbolicDim) else size for size in value.shape
    ]


def _reshape_target(source: Sizes, result: Sizes) -> list[int] | None:
    # A size of zero would copy the size of the input.
    if 0 in result:
        return None
    unknown = [axis for axis, size in enumerate(result) if not isinstance(size, int)]
    if all(
        axis < len(source) and result[axis] is not None and source[axis] == result[axis]
        for axis in unknown
    ):
        placeholder = 0
    elif len(unknown) == 1:
        placeholder = -1
    else:
        # ONNX Runtime cannot calculate a size beside a copied one of an empty array.
        return None
    return [size if isinstance(size, int) else placeholder for size in result]


def _expand_target(source: Sizes, result: Sizes) -> list[int] | None:
    # ONNX Runtime drops an Expand whose constant shape makes a size 0.
    if 0 in result:
        return None
    aligned = [1] * (len(result) - len(source)) + source
    target: list[int] = []
    for before, after in zip(aligned, result, strict=True):
        if isinstance(after, int):
            target.append(after)
        elif after is not None and after == before:
            target.append(1)
        else:
            return None
    return target


def _known_target(node: ir.Node) -> list[int] | None:
    if node.domain not in STANDARD_DOMAINS or node.op_type not in {"Reshape", "Expand"}:
        return None
    target = node.inputs[1]
    if target is None or ir.convenience.get_const_tensor(target) is not None:
        return None
    source, result = _sizes(node.inputs[0]), _sizes(node.outputs[0])
    if source is None or result is None:
        return None
    if node.op_type == "Expand":
        return _expand_target(source, result)
    return _reshape_target(source, result)


def store_known_shapes(model: ir.Model) -> None:
    """Replace calculated shapes by constants with the same effect."""
    names: FreshNames = FreshNames(model)
    for graph, _ in model_graphs(model):
        for node in list(graph.all_nodes()):
            target = _known_target(node)
            if target is None or node.graph is None:
                continue
            shape: ir.Value = ir.Value(
                name=names.fresh("shape"),
                shape=ir.Shape([len(target)]),
                type=ir.TensorType(ir.DataType.INT64),
            )
            tensor: ir.TensorProtocol = ir.Tensor(
                np.asarray(target, np.int64), name=shape.name
            )
            shape.const_value = tensor
            constant: ir.Node = ir.Node(
                "",
                "Constant",
                [],
                [ir.AttrTensor("value", tensor)],
                outputs=[shape],
                name=names.fresh("Constant"),
            )
            node.graph.insert_before(node, constant)
            node.replace_input_with(1, shape)
            # The sizes of zero now stand for sizes of the input.
            node.attributes.pop("allowzero", None)


def _empty_shape(value: ir.Value | None) -> list[int] | None:
    """The shape of an array without elements if all of its sizes are known."""
    sizes = _sizes(value) or []
    known = [size for size in sizes if isinstance(size, int)]
    return known if len(known) == len(sizes) and 0 in known else None


def store_empty_results(model: ir.Model) -> None:
    """Calculate no array without elements beside a constant without elements."""
    names: FreshNames = FreshNames(model)
    for graph, _ in model_graphs(model):
        for node in graph.all_nodes():
            if (
                node.domain not in STANDARD_DOMAINS
                or node.op_type not in _REMOVED_BESIDE_EMPTY_CONSTANTS
            ):
                continue
            result = node.outputs[0]
            shape = _empty_shape(result)
            if shape is not None and result.dtype is not None:
                tensor: ir.TensorProtocol = ir.Tensor(
                    np.zeros(shape, result.dtype.numpy()),
                    dtype=result.dtype,
                    name=result.name,
                )
                node.op_type = "Constant"
                node.name = names.fresh("Constant")
                node.resize_inputs(0)
                node.attributes.clear()
                node.attributes.add(ir.AttrTensor("value", tensor))
                result.const_value = tensor
                continue
            left, right = node.inputs
            if _empty_shape(right) is not None:
                left, right = right, left
            elif _empty_shape(left) is None:
                continue
            # Only a constant on the right of a subtraction counts as 0. The sizes of
            # the operand on the right are not all known, so it is no constant.
            node.op_type = "Sub"
            node.replace_input_with(0, left)
            node.replace_input_with(1, right)


def _before_expand(value: ir.Value | None) -> ir.Value | None:
    """The array that an ``Expand`` repeats, without axes of size 1 in front."""
    expand = value.producer() if value is not None else None
    if expand is None or expand.domain != "" or expand.op_type != "Expand":
        return None
    source = expand.inputs[0]
    layout = source.producer() if source is not None else None
    if (
        layout is not None
        and layout.domain == ""
        and layout.op_type in {"Reshape", "Unsqueeze"}
    ):
        before, after = _sizes(layout.inputs[0]), _sizes(source)
        if (
            before is not None
            and after is not None
            and None not in after
            and after == [1] * (len(after) - len(before)) + before
        ):
            return layout.inputs[0]
    return source


def broadcast_in_operators(graph: ir.Graph) -> None:
    """Pass arrays to elementwise operators as they are before an ``Expand``."""
    for node in graph.all_nodes():
        if node.domain != "" or node.op_type not in BROADCASTING_OPERATORS:
            continue
        result = _sizes(node.outputs[0])
        if result is None or None in result:
            continue
        for index, value in enumerate(node.inputs):
            source = _before_expand(value)
            if source is None:
                continue
            shapes = [other.shape for other in node.inputs if other is not None]
            shapes[index] = source.shape
            sizes = broadcast_dimensions(shapes)
            if sizes is not None and ir.Shape(sizes) == node.outputs[0].shape:
                node.replace_input_with(index, source)
