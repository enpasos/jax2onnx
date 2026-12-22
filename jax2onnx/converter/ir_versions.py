# jax2onnx/converter/ir_versions.py

"""Declare an ONNX IR version that covers the data types of a model.

Exports declare IR version 10, which every supported ONNX Runtime loads. Some
data types entered ONNX with a later IR version, and from ONNX 1.24
``onnx.checker.check_model`` rejects a model that uses one of them under an
older version. Only such models are raised, and only as far as they need.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Final

import onnx_ir as ir

from jax2onnx.ir_utils import iter_ir_functions

# Types that IR version 10 already covers are left out.
_FIRST_IR_VERSION: Final[dict[ir.DataType, int]] = {
    ir.DataType.FLOAT4E2M1: 11,
    ir.DataType.FLOAT8E8M0: 12,
    ir.DataType.INT2: 13,
    ir.DataType.UINT2: 13,
}


def _value_dtypes(value: ir.Value | None) -> Iterator[ir.DataType]:
    if value is None:
        return
    if value.dtype is not None:
        yield value.dtype
    if value.const_value is not None:
        yield value.const_value.dtype


def _node_dtypes(node: ir.Node) -> Iterator[ir.DataType]:
    for value in (*node.inputs, *node.outputs):
        yield from _value_dtypes(value)
    for attribute in node.attributes.values():
        if attribute.type == ir.AttributeType.TENSOR:
            yield attribute.as_tensor().dtype
        elif attribute.type == ir.AttributeType.TENSORS:
            for tensor in attribute.as_tensors():
                yield tensor.dtype


def _model_dtypes(model: ir.Model) -> Iterator[ir.DataType]:
    graphs: list[ir.Graph] = list(model.graphs())
    functions: list[ir.Function] = list(iter_ir_functions(model.functions))
    for function in functions:
        graphs.extend(function.subgraphs())
    for graph in graphs:
        for value in graph.initializers.values():
            yield from _value_dtypes(value)
    scopes: list[ir.Graph | ir.Function] = [*graphs, *functions]
    for scope in scopes:
        for value in (*scope.inputs, *scope.outputs):
            yield from _value_dtypes(value)
        for node in scope:
            yield from _node_dtypes(node)


def raise_ir_version_for_dtypes(model: ir.Model) -> None:
    """Raise ``model.ir_version`` to the first version that has its data types."""
    required = (_FIRST_IR_VERSION.get(dtype, 0) for dtype in _model_dtypes(model))
    model.ir_version = max(model.ir_version, *required, 0)
