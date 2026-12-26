# jax2onnx/converter/known_shapes.py

"""Calculate no shape and copy no array that the model does not need.

A lowering reads the size of a symbolic axis from an input and joins it with the
other sizes. ONNX has shorter forms: ``Reshape`` copies the size of an input axis
for 0 and calculates one size for -1, and ``Expand`` keeps the size of an axis for
1. The nodes that read the sizes are then unused. ``Unsqueeze`` and ``Squeeze`` need no
size at all.

One operator can also do the work of several layout changes in a row. An axis of size 1
that a read adds to its result, only for the next operator to remove it, is not added at
all.

Elementwise operators broadcast their inputs, so an ``Expand`` before them often has
no effect other than a copy.

The shape of an array without elements says everything about it.
"""

from __future__ import annotations

from collections.abc import Container
from typing import Final, TypeAlias, TypeGuard

import numpy as np
import onnx_ir as ir

from .value_metadata import BROADCASTING_OPERATORS, broadcast_dimensions
from .work_types import FreshNames, STANDARD_DOMAINS, model_graphs

# The number or the name of each size, or None for a size without a name.
Sizes: TypeAlias = list[int | str | None]

# These keep the elements of an array and their order.
_LAYOUT_CHANGES: Final[frozenset[str]] = frozenset({"Reshape", "Squeeze", "Unsqueeze"})
# Before this opset, the axes of ``Squeeze`` and ``Unsqueeze`` are an attribute.
_AXES_ARE_AN_INPUT: Final[int] = 13
# ONNX Runtime before 1.27 removes these operators if an operand is a constant without
# elements, as if it were 0 or 1. The result then has the shape of the other operand,
# or the model does not load.
_REMOVED_BESIDE_EMPTY_CONSTANTS: Final[frozenset[str]] = frozenset(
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


def _remove_if_unused(value: ir.Value | None) -> None:
    """Remove the nodes that calculate ``value`` if nothing reads it any more."""
    node = value.producer() if value is not None else None
    if node is None or node.graph is None:
        return
    if any(result.uses() or result.is_graph_output() for result in node.outputs):
        return
    operands = list(node.inputs)
    node.graph.remove(node, safe=True)
    for operand in operands:
        _remove_if_unused(operand)


def _store(
    node: ir.Node, numbers: list[int] | int, kind: str, names: FreshNames
) -> None:
    """Let ``node`` read ``numbers`` as a constant in place of its second input."""
    if node.graph is None:
        return
    array: np.ndarray = np.asarray(numbers, np.int64)
    value: ir.Value = ir.Value(
        name=names.fresh(kind),
        shape=ir.Shape(array.shape),
        type=ir.TensorType(ir.DataType.INT64),
    )
    tensor: ir.TensorProtocol = ir.Tensor(array, name=value.name)
    value.const_value = tensor
    constant: ir.Node = ir.Node(
        "",
        "Constant",
        [],
        [ir.AttrTensor("value", tensor)],
        outputs=[value],
        name=names.fresh("Constant"),
    )
    node.graph.insert_before(node, constant)
    node.resize_inputs(2)
    before = node.inputs[1]
    node.replace_input_with(1, value)
    # Its nodes read the size of an array that other rules could change otherwise.
    _remove_if_unused(before)


def _use_target(node: ir.Node, target: list[int], names: FreshNames) -> None:
    """Let ``node``, a ``Reshape`` or ``Expand``, read ``target`` as a constant."""
    _store(node, target, "shape", names)
    # The sizes of zero now stand for sizes of the input.
    node.attributes.pop("allowzero", None)


def _become(node: ir.Node, op_type: str, names: FreshNames) -> None:
    if node.op_type != op_type:
        if node.name and node.op_type in node.name:
            node.name = names.fresh(node.name.replace(node.op_type, op_type))
        node.op_type = op_type
        node.attributes.clear()


def _added_ones(before: Sizes, after: Sizes) -> list[int] | None:
    """The axes of size 1 that ``after`` has in addition, if nothing else differs."""
    axes, remaining = [], list(before)
    for axis, size in enumerate(after):
        if remaining and size is not None and remaining[0] == size:
            remaining.pop(0)
        elif size == 1:
            axes.append(axis)
        else:
            return None
    return None if remaining else axes


def _add_or_remove_ones(node: ir.Node, names: FreshNames) -> bool:
    """Turn a ``Reshape`` that only adds or removes axes of size 1 into the operator
    that names these axes."""
    source, result = _sizes(node.inputs[0]), _sizes(node.outputs[0])
    if source is None or result is None or None in (*source, *result):
        return False
    for op_type, axes in (
        ("Unsqueeze", _added_ones(source, result)),
        ("Squeeze", _added_ones(result, source)),
    ):
        if axes:
            _become(node, op_type, names)
            _store(node, axes, "axes", names)
            return True
    return False


def _has_calculated_target(node: ir.Node) -> bool:
    if node.domain not in STANDARD_DOMAINS or node.op_type != "Reshape":
        return False
    target = node.inputs[1]
    return target is not None and ir.convenience.get_const_tensor(target) is None


def store_known_shapes(model: ir.Model) -> None:
    """Replace calculated shapes by constants with the same effect."""
    names: FreshNames = FreshNames(model)
    for graph, opset in model_graphs(model):
        for node in list(graph.all_nodes()):
            target = _known_target(node)
            if target is not None and node.graph is not None:
                _use_target(node, target, names)
            elif opset >= _AXES_ARE_AN_INPUT and _has_calculated_target(node):
                _add_or_remove_ones(node, names)


def _is_operator(node: ir.Node | None, op_types: Container[str]) -> TypeGuard[ir.Node]:
    return (
        node is not None
        and node.domain in STANDARD_DOMAINS
        and node.op_type in op_types
    )


def _producer_for(reader: ir.Node, value: ir.Value | None) -> ir.Node | None:
    """The node that calculates ``value``, if nothing but ``reader`` needs it."""
    node = value.producer() if value is not None else None
    if value is None or node is None or node.graph is not reader.graph:
        return None
    return None if value.is_graph_output() or len(value.uses()) != 1 else node


def _known_reshape(source: ir.Value | None, result: Sizes | None) -> list[int] | None:
    """The target of a ``Reshape`` from ``source`` to an array of other sizes."""
    before = _sizes(source)
    if before is None or None in before or result is None or None in result:
        return None
    return _reshape_target(before, result)


def _change_layout(
    node: ir.Node,
    source: ir.Value | None,
    target: list[int],
    names: FreshNames,
    opset: int,
) -> None:
    """Let ``node`` turn ``source`` into its result, as a ``Reshape`` to ``target`` does."""
    node.replace_input_with(0, source)
    if opset >= _AXES_ARE_AN_INPUT and _add_or_remove_ones(node, names):
        return
    _become(node, "Reshape", names)
    _use_target(node, target, names)


def _added_axes(read: ir.Node, rank: int) -> dict[int, int]:
    """The axes that positions of the given rank add to the result of a read.

    Each axis of the result is a key, and its value is the axis of the positions.
    """
    data = read.inputs[0]
    if data is None or data.shape is None:
        return {}
    if read.op_type == "GatherND":
        shared = read.attributes.get_int("batch_dims", 0)
        return {axis: axis for axis in range(shared, rank - 1)}
    first = read.attributes.get_int("axis", 0) % max(len(data.shape), 1)
    return {first + axis: axis for axis in range(rank)}


def _add_no_removed_axes(squeeze: ir.Node, names: FreshNames, opset: int) -> None:
    """Drop ``squeeze`` if it removes axes that only the positions of a read add."""
    read = _producer_for(squeeze, squeeze.inputs[0])
    if not _is_operator(read, {"Gather", "GatherND"}) or len(squeeze.inputs) != 2:
        return
    # The operator that arranged the positions, and those that converted them later.
    converted: list[ir.Node] = []
    layout = _producer_for(read, read.inputs[1])
    while _is_operator(layout, {"Cast"}):
        converted.append(layout)
        layout = _producer_for(layout, layout.inputs[0])
    axes = squeeze.inputs[1]
    tensor = None if axes is None else ir.convenience.get_const_tensor(axes)
    result, squeezed = read.outputs[0], squeeze.outputs[0]
    if not _is_operator(layout, _LAYOUT_CHANGES) or tensor is None:
        return
    sizes = _sizes(layout.outputs[0])
    if sizes is None or result.shape is None or squeezed.shape is None:
        return
    added = _added_axes(read, len(sizes))
    removed = {int(axis) % len(result.shape) for axis in tensor.numpy().reshape(-1)}
    if not removed <= added.keys():
        return
    dropped = {added[axis] for axis in removed}
    sizes = [size for axis, size in enumerate(sizes) if axis not in dropped]
    target = _known_reshape(layout.inputs[0], sizes)
    if target is None or squeeze.graph is None:
        return
    for node in (layout, *converted):
        node.outputs[0].shape = ir.Shape(sizes)
    _change_layout(layout, layout.inputs[0], target, names, opset)
    result.shape = squeezed.shape
    ir.convenience.replace_all_uses_with(squeezed, result, replace_graph_outputs=True)
    squeeze.graph.remove(squeeze, safe=True)


def _target_for_any_input(node: ir.Node) -> list[int] | None:
    """The target of ``node`` if it is a constant that copies no size of the input."""
    shape = node.inputs[1] if node.op_type == "Reshape" else None
    tensor = None if shape is None else ir.convenience.get_const_tensor(shape)
    if tensor is None:
        return None
    target: list[int] = tensor.numpy().tolist()
    return None if 0 in target else target


def _merge_with_earlier_ones(node: ir.Node, names: FreshNames, opset: int) -> None:
    """Let the layout change ``node`` read the array before earlier layout changes."""
    result, own_target = _sizes(node.outputs[0]), _target_for_any_input(node)
    given = _sizes(node.inputs[0])
    found: tuple[ir.Value | None, list[int] | None] | None = None
    reader = node
    while _is_operator(
        earlier := _producer_for(reader, reader.inputs[0]), _LAYOUT_CHANGES
    ):
        reader = earlier
        source, target = reader.inputs[0], own_target
        if target is None:
            target = _known_reshape(source, result)
        if given is not None and None not in given and _sizes(source) == given:
            # The earlier ones have no effect together.
            found = source, None
        elif target is not None:
            found = source, target
    if found is None:
        return
    source, target = found
    if target is None:
        node.replace_input_with(0, source)
    else:
        _change_layout(node, source, target, names, opset)


def merge_layout_changes(model: ir.Model) -> None:
    """Let one operator do what several layout changes in a row do."""
    names: FreshNames = FreshNames(model)
    for graph, opset in model_graphs(model):
        for node in list(graph.all_nodes()):
            if _is_operator(node, {"Squeeze"}):
                _add_no_removed_axes(node, names, opset)
        for node in list(graph.all_nodes()):
            if _is_operator(node, _LAYOUT_CHANGES):
                _merge_with_earlier_ones(node, names, opset)


def _single_position(read: ir.Node) -> tuple[int, int] | None:
    """The axis and the position of the only entry that ``read``, a ``Slice``, takes."""
    bounds = [
        None if value is None else ir.convenience.get_const_tensor(value)
        for value in read.inputs[1:]
    ]
    before, after = _sizes(read.inputs[0]), _sizes(read.outputs[0])
    if None in bounds or len(bounds) not in (3, 4) or before is None or after is None:
        return None
    starts, _, axes, *steps = (
        bound.numpy().reshape(-1).tolist() for bound in bounds if bound is not None
    )
    if len(axes) != 1 or any(step < 0 for (step,) in steps):
        return None
    axis, position = axes[0] % len(before), starts[0]
    size = before[axis]
    # A Slice moves a start before the first entry, and a Gather does not.
    is_inside = position >= -1 or (isinstance(size, int) and position >= -size)
    return (axis, position) if is_inside and after[axis] == 1 else None


def _read_with_gather(node: ir.Node, names: FreshNames) -> None:
    """Let ``node``, which removes an axis, read the only entry of this axis."""
    part = node.inputs[0]
    read = part.producer() if part is not None else None
    result = _sizes(node.outputs[0])
    if not _is_operator(read, {"Slice"}) or read.graph is not node.graph:
        return
    found, before = _single_position(read), _sizes(part)
    if found is None or before is None or result is None or None in result:
        return
    axis, position = found
    if result == before[:axis] + before[axis + 1 :]:
        node.replace_input_with(0, read.inputs[0])
        _become(node, "Gather", names)
        node.attributes["axis"] = ir.AttrInt64("axis", axis)
        _store(node, position, "index", names)
        _remove_if_unused(part)


def read_single_positions(model: ir.Model) -> None:
    """Read ``x[:, 0]`` with a ``Gather`` in place of a ``Slice`` and a ``Squeeze``."""
    names: FreshNames = FreshNames(model)
    for graph, opset in model_graphs(model):
        for node in list(graph.all_nodes()):
            if opset >= 11 and _is_operator(node, {"Reshape", "Squeeze"}):
                _read_with_gather(node, names)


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
            if not _is_operator(node, _REMOVED_BESIDE_EMPTY_CONSTANTS):
                continue
            result = node.outputs[0]
            shape = _empty_shape(result)
            if shape is not None and result.dtype is not None:
                tensor: ir.TensorProtocol = ir.Tensor(
                    np.zeros(shape, result.dtype.numpy()),
                    dtype=result.dtype,
                    name=result.name,
                )
                _become(node, "Constant", names)
                node.resize_inputs(0)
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
            _become(node, "Sub", names)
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
