# jax2onnx/converter/int64_extrema.py

"""Find the larger or smaller of INT64 values without a runtime error.

ONNX Runtime before 1.32 reads the lower half of an INT64 value as a signed
number in ``Max``, ``Min``, ``Clip``, ``ReduceMax`` and ``ReduceMin``. Values
that agree in the upper half are then ordered wrongly: the larger of 1 and
3,000,000,000 is 1. ``Less``, ``Greater``, ``ArgMax`` and ``ArgMin`` are right,
so ``compare_int64_exactly`` uses them instead.

Numbers that fit into INT32 are not affected. Nodes whose operands always do,
such as sizes, positions and numbers from smaller types, remain as they are.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, NamedTuple

import jax.numpy as jnp
import numpy as np
import onnx_ir as ir

from .value_metadata import broadcast_dimensions
from .work_types import (
    STANDARD_DOMAINS,
    FreshNames,
    attribute_graphs,
    model_graphs,
    tensor_dtype,
)


class _Range(NamedTuple):
    """The smallest and the largest number that a value can contain."""

    low: int
    high: int


_INT32: Final[_Range] = _Range(-(2**31), 2**31 - 1)
# Sizes and positions, because no axis is longer.
_SIZE: Final[_Range] = _Range(0, 2**31 - 1)
_BOOL: Final[_Range] = _Range(0, 1)

# The results are some of the numbers in these inputs.
_SELECTIONS: Final[dict[str, slice]] = {
    "Concat": slice(None),
    "Expand": slice(1),
    "Gather": slice(1),
    "GatherElements": slice(1),
    "GatherND": slice(1),
    "Identity": slice(1),
    "Range": slice(2),
    "ReduceMax": slice(1),
    "ReduceMin": slice(1),
    "Reshape": slice(1),
    "Slice": slice(1),
    "Split": slice(1),
    "Squeeze": slice(1),
    "Transpose": slice(1),
    "Unsqueeze": slice(1),
    "Where": slice(1, 3),
}


def _type_range(dtype: ir.DataType) -> _Range | None:
    if dtype is ir.DataType.BOOL:
        return _BOOL
    if dtype is ir.DataType.INT64 or not jnp.issubdtype(dtype.numpy(), jnp.integer):
        return None
    limits = jnp.iinfo(dtype.numpy())
    return _Range(int(limits.min), int(limits.max))


def _within_type(found: _Range, dtype: ir.DataType | None) -> _Range:
    """Numbers outside the type of a result wrap around and can become any other."""
    limits = None if dtype is None else _type_range(dtype)
    if limits is None or (limits.low <= found.low and found.high <= limits.high):
        return found
    return limits


def _common_shape(values: Sequence[ir.Value | None]) -> ir.Shape | None:
    dimensions = broadcast_dimensions([v.shape for v in values if v is not None])
    return None if dimensions is None else ir.Shape(dimensions)


class _Rewriter:
    def __init__(self, model: ir.Model) -> None:
        self._names: FreshNames = FreshNames(model)
        self._ranges: dict[ir.Value, _Range] = {}

    def visit(self, node: ir.Node) -> None:
        """Rewrite ``node`` if needed. Nodes must arrive in topological order."""
        if node.domain not in STANDARD_DOMAINS:
            return
        if node.op_type == "Loop":
            for body in attribute_graphs(node):
                self._ranges[body.inputs[0]] = _SIZE
            return
        found = self._result_range(node)
        if found is not None:
            for output in node.outputs:
                self._ranges[output] = _within_type(found, output.dtype)
        elif node.op_type == "TopK":
            self._ranges[node.outputs[1]] = _SIZE
        if node.op_type in {"Max", "Min", "Clip", "ReduceMax", "ReduceMin"}:
            self._rewrite(node)

    def _range(self, value: ir.Value | None) -> _Range | None:
        """The range of integers in ``value`` if it is known."""
        dtype = tensor_dtype(value)
        if value is None or dtype is None:
            return None
        if value in self._ranges:
            return self._ranges[value]
        constant = ir.convenience.get_const_tensor(value)
        # A graph input keeps its default only until the caller overrides it.
        if constant is not None and not value.is_graph_input():
            numbers = np.asarray(constant.numpy())
            if numbers.size and jnp.issubdtype(numbers.dtype, jnp.integer):
                return _Range(int(numbers.min()), int(numbers.max()))
        return _type_range(dtype)

    def _result_range(self, node: ir.Node) -> _Range | None:
        name = node.op_type
        if name in {"ArgMax", "ArgMin", "NonZero", "Shape", "Size"}:
            return _SIZE
        if name == "Cast":
            source, target = self._range(node.inputs[0]), node.outputs[0].dtype
            return source if target is ir.DataType.INT64 else None
        if name in _SELECTIONS:
            operands = node.inputs[_SELECTIONS[name]]
        elif name in {"Add", "Sub", "Mul", "Max", "Min", "Clip", "Neg", "Abs"}:
            operands = node.inputs
        else:
            return None
        ranges = [self._range(value) for value in operands if value is not None]
        known = [entry for entry in ranges if entry is not None]
        if len(known) != len(ranges) or not known:
            return None
        corners = [bound for entry in known for bound in entry]
        if name == "Neg":
            corners = [-bound for bound in corners]
        elif name == "Abs":
            corners = [0, *map(abs, corners)]
        elif name in {"Add", "Sub", "Mul"}:
            first, second = known
            if name == "Sub":
                second = _Range(-second.high, -second.low)
            corners = [a * b if name == "Mul" else a + b for a in first for b in second]
        elif name == "Max":
            return _Range(max(r.low for r in known), max(r.high for r in known))
        elif name == "Min":
            return _Range(min(r.low for r in known), min(r.high for r in known))
        return _Range(min(corners), max(corners))

    def _rewrite(self, node: ir.Node) -> None:
        if tensor_dtype(node.inputs[0]) is not ir.DataType.INT64:
            return
        reduces = node.op_type.startswith("Reduce")
        operands = node.inputs[:1] if reduces else node.inputs
        ranges = [self._range(value) for value in operands if value is not None]
        if all(
            entry is not None and _INT32.low <= entry.low and entry.high <= _INT32.high
            for entry in ranges
        ):
            return
        if reduces:
            self._reduce(node)
        elif node.op_type == "Clip":
            self._select(node, ("Max", "Min"), node.inputs[1:])
        else:
            others = node.inputs[1:]
            self._select(node, [node.op_type] * len(others), others)

    def _add(
        self,
        node: ir.Node,
        op_type: str,
        inputs: Sequence[ir.Value | None],
        dtype: ir.DataType,
        shape: ir.Shape | None,
        attributes: dict[str, int | ir.TensorProtocol] | None = None,
    ) -> ir.Value:
        """Insert a node in front of ``node`` and return its result."""
        name = self._names.fresh(f"{node.outputs[0].name or 'value'}_{op_type}")
        result = ir.Value(name=name, type=ir.TensorType(dtype), shape=shape)
        new = ir.node(
            op_type,
            inputs,
            attributes,
            outputs=[result],
            name=self._names.fresh(f"{name}_node"),
            metadata_props=dict(node.metadata_props),
        )
        assert node.graph is not None
        node.graph.insert_before(node, new)
        return result

    def _become(
        self,
        node: ir.Node,
        op_type: str,
        inputs: Sequence[ir.Value | None],
        attributes: dict[str, int] | None = None,
    ) -> None:
        """Turn ``node`` into another operator that computes the same result."""
        node.op_type = op_type
        node.resize_inputs(len(inputs))
        for index, value in enumerate(inputs):
            node.replace_input_with(index, value)
        node.attributes.clear()
        for name, number in (attributes or {}).items():
            node.attributes.add(ir.AttrInt64(name, number))

    def _select(
        self,
        node: ir.Node,
        extrema: Sequence[str],
        limits: Sequence[ir.Value | None],
    ) -> None:
        steps = [step for step in zip(extrema, limits) if step[1] is not None]
        choice: list[ir.Value | None] = [node.inputs[0]]
        for extremum, limit in steps:
            current = choice[0]
            if len(choice) > 1:
                current = self._add(
                    node, "Where", choice, ir.DataType.INT64, _common_shape(choice)
                )
            comparison = "Less" if extremum == "Max" else "Greater"
            pair = [current, limit]
            is_replaced = self._add(
                node, comparison, pair, ir.DataType.BOOL, _common_shape(pair)
            )
            choice = [is_replaced, limit, current]
        self._become(node, "Where" if steps else "Identity", choice)

    def _reduce(self, node: ir.Node) -> None:
        values = node.inputs[0]
        if values is None or values.shape is None:
            return
        rank = len(values.shape)
        axes: list[int] = []
        if len(node.inputs) > 1 and node.inputs[1] is not None:
            constant = ir.convenience.get_const_tensor(node.inputs[1])
            if constant is None:
                return
            axes = sorted({int(axis) % rank for axis in constant.numpy()})
        if not axes:
            keeps_all_axes = node.attributes.get_int("noop_with_empty_axes", 0)
            if keeps_all_axes or not rank:
                return
            axes = list(range(rank))
        keepdims = node.attributes.get_int("keepdims", 1)
        position = "ArgMax" if node.op_type == "ReduceMax" else "ArgMin"
        dims = list(values.shape)
        for axis in axes:
            dims[axis] = 1
            found = self._add(
                node,
                position,
                [values],
                ir.DataType.INT64,
                ir.Shape(dims),
                {"axis": axis, "keepdims": 1},
            )
            if keepdims and axis == axes[-1]:
                self._become(node, "GatherElements", [values, found], {"axis": axis})
                return
            values = self._add(
                node,
                "GatherElements",
                [values, found],
                ir.DataType.INT64,
                ir.Shape(dims),
                {"axis": axis},
            )
        removed = self._add(
            node,
            "Constant",
            [],
            ir.DataType.INT64,
            ir.Shape([len(axes)]),
            {"value": ir.tensor(np.asarray(axes, dtype=np.int64))},
        )
        self._become(node, "Squeeze", [values, removed])


def compare_int64_exactly(model: ir.Model) -> None:
    """Replace the INT64 extrema that old ONNX Runtime versions compute wrongly."""
    rewriter = _Rewriter(model)
    for graph, _ in model_graphs(model):
        for node in list(graph.all_nodes()):
            rewriter.visit(node)
