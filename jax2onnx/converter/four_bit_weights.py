# jax2onnx/converter/four_bit_weights.py

"""Orient immutable four-bit dense weights after attaching state defaults.

ONNX Runtime recognizes DequantizeLinear on the right of a matrix product
when the initializer is stored in (input, output) order. Four-bit codes are
not legal inputs to every layout operator. Change the storage of a private
initializer instead of adding an operator on its codes.
"""

from __future__ import annotations

from collections.abc import Set
from dataclasses import dataclass
from typing import Final

import numpy as np
import onnx_ir as ir

from .dequantize_placement import (
    _CAST,
    _DEQUANTIZE,
    _GEMM,
    _add_bias_separately,
    _is_loop,
    _is_loop_invariant,
    _is_standard,
    _readers_in_body,
)

_FOUR_BIT: Final = frozenset({ir.DataType.INT4, ir.DataType.UINT4})
_TRANSPOSE: Final = frozenset({"Transpose"})
_MATMUL: Final = frozenset({"MatMul"})


@dataclass(frozen=True)
class _Product:
    node: ir.Node
    cast: ir.Node | None
    transpose: ir.Node | None
    loops: list[tuple[ir.Node, int]]


def _reader(value: ir.Value) -> tuple[ir.Node, int] | None:
    uses = value.uses()
    if value.is_graph_output() or len(uses) != 1:
        return None
    ((node, index),) = uses
    return (node, index) if node.graph is value.graph else None


def _product(dq: ir.Node) -> _Product | None:
    """Follow a single unobservable path from DQ to a transposed right operand."""
    use = _reader(dq.outputs[0])
    cast = None
    if use and use[1] == 0 and _is_standard(use[0], _CAST):
        cast = use[0]
        use = _reader(cast.outputs[0])

    loops: list[tuple[ir.Node, int]] = []
    while use and _is_loop(use[0]):
        loop, index = use
        if index < 2 or loop.overload:
            return None
        final = loop.outputs[index - 2]
        body = loop.attributes["body"].as_graph()
        state, carried = body.inputs[index], body.outputs[index - 1]
        if (
            final.uses()
            or final.is_graph_output()
            or carried.uses()
            or state.is_graph_output()
            or not _is_loop_invariant(state, carried)
        ):
            return None
        readers = _readers_in_body(state, carried)
        if len(readers) != 1 or readers[0][0].graph is not body:
            return None
        loops.append((loop, index))
        use = readers[0]

    transpose = None
    if use and use[1] == 0 and _is_standard(use[0], _TRANSPOSE):
        transpose = use[0]
        if tuple(transpose.attributes.get_ints("perm", ())) != (1, 0):
            return None
        use = _reader(transpose.outputs[0])

    if not use or use[1] != 1:
        return None
    node = use[0]
    if _is_standard(node, _GEMM):
        if (
            node.attributes.get_int("transA", 0) != 0
            or node.attributes.get_int("transB", 0) != int(transpose is None)
            or node.attributes.get_float("alpha", 1.0) != 1.0
        ):
            return None
        # A loop body is lowered before its captured weight is identified as
        # quantized. Separate its bias just as the dense plugin does outside.
        if len(node.inputs) != 2 and not (
            loops
            and len(node.inputs) == 3
            and node.inputs[2] is not None
            and node.attributes.get_float("beta", 1.0) == 1.0
        ):
            return None
    elif transpose is None or not _is_standard(node, _MATMUL):
        return None
    return _Product(node, cast, transpose, loops)


def _transpose_shape(value: ir.Value) -> None:
    if value.shape is not None:
        value.shape = ir.Shape(value.shape[::-1])


def _transpose_initializer(value: ir.Value) -> None:
    original = value.const_value
    assert original is not None
    # numpy() exposes one logical element per lane. The IR serializer packs
    # these in the new order, including a zero high nibble for an odd tail.
    tensor = ir.tensor(
        np.ascontiguousarray(original.numpy().T),
        name=original.name,
        doc_string=original.doc_string,
    )
    tensor.metadata_props.update(original.metadata_props)
    value.const_value = tensor
    _transpose_shape(value)


def _remove_invariant(loop: ir.Node, index: int) -> None:
    """Drop the unused carry from both Loop signatures, keeping scan results."""
    graph = loop.graph
    assert graph is not None
    body = loop.attributes["body"].as_graph()
    carried = body.outputs.pop(index - 1)
    identity = carried.producer()
    assert identity is not None
    body.remove(identity, safe=True)
    body.inputs.pop(index)
    retained = [v for i, v in enumerate(loop.outputs) if i != index - 2]
    outputs = [
        ir.Value(
            name=v.name,
            type=v.type,
            shape=v.shape,
            doc_string=v.doc_string,
            metadata_props=dict(v.metadata_props),
        )
        for v in retained
    ]
    replacement = ir.Node(
        "",
        "Loop",
        inputs=[v for i, v in enumerate(loop.inputs) if i != index],
        attributes=loop.attributes,
        outputs=outputs,
        version=loop.version,
        name=loop.name,
        doc_string=loop.doc_string,
        metadata_props=dict(loop.metadata_props),
    )
    graph.insert_before(loop, replacement)
    ir.convenience.replace_all_uses_with(retained, outputs, replace_graph_outputs=True)
    graph.remove(loop, safe=True)


def _move_into_body(
    dq: ir.Node, operands: tuple[ir.Value, ...], product: _Product
) -> None:
    """Store the sole copy in the body. An outer capture breaks ORT 1.28 fusion."""
    graph, body = dq.graph, product.node.graph
    assert graph is not None and body is not None
    nodes = [dq] if product.cast is None else [dq, product.cast]
    result = nodes[-1].outputs[0]
    if product.transpose is None:
        product.node.replace_input_with(1, result)
    else:
        product.transpose.replace_input_with(0, result)
    for loop, index in reversed(product.loops):
        _remove_invariant(loop, index)
    graph.remove(nodes)
    for node in nodes:
        # Match the rank-only intermediate shapes of a postprocessed body.
        node.outputs[0].shape = ir.Shape([None, None])
    for value in operands:
        assert value.name is not None
        del graph.initializers[value.name]
        body.register_initializer(value)
    body.insert_before(body[0], nodes)


def _orient(dq: ir.Node, protected: Set[ir.Value]) -> None:
    if len(dq.inputs) != 3:
        return
    codes, scale, zero = dq.inputs
    if (
        codes is None
        or codes.dtype not in _FOUR_BIT
        or scale is None
        or zero is None
        or zero.dtype != codes.dtype
    ):
        return
    operands = (codes, scale, zero)
    if any(
        not value.is_initializer()
        or value.graph is not dq.graph
        or value.is_graph_input()
        or value.is_graph_output()
        or value.const_value is None
        for value in operands
    ):
        return
    assert (
        codes.const_value is not None
        and scale.const_value is not None
        and zero.const_value is not None
    )
    shape = codes.const_value.shape
    params = scale.const_value.shape
    if len(shape) != 2 or params != zero.const_value.shape:
        return
    rows, width = shape.numpy()
    block = dq.attributes.get_int("block_size", 0)
    axis = dq.attributes.get_int("axis", 1)
    if block:
        if (
            block < 2
            or axis not in (1, -1)
            or params != ir.Shape([rows, (width + block - 1) // block])
        ):
            return
    elif len(params) and (params != ir.Shape([rows]) or axis not in (0, -2)):
        return

    product = _product(dq)
    if product is None:
        return
    transposed = operands if block else (codes,)
    changed = operands if product.loops else transposed
    if any(value in protected or len(value.uses()) != 1 for value in changed):
        return
    node = product.node
    original_rhs = node.inputs[1]
    assert original_rhs is not None
    if product.loops:
        body = node.graph
        assert body is not None
        # A custom state name is assigned after the ordinary scope-name pass.
        names = {v.name for v in body.inputs} | set(body.initializers)
        names.update(v.name for node in body for v in node.outputs)
        if (
            any(value.name in names for value in operands)
            or dq.outputs[0].name in names
            or (product.cast is not None and product.cast.outputs[0].name in names)
        ):
            return
        _move_into_body(dq, operands, product)

    for value in transposed:
        _transpose_initializer(value)
    if len(params):
        dq.attributes["axis"] = ir.AttrInt64("axis", 0 if block else 1)
    _transpose_shape(dq.outputs[0])
    if product.cast is not None:
        _transpose_shape(product.cast.outputs[0])

    if product.transpose is None:
        node.attributes["transB"] = ir.AttrInt64("transB", 0)
    else:
        assert node.graph is not None
        node.replace_input_with(1, product.transpose.inputs[0])
        node.graph.remove(product.transpose, safe=True)
    if len(node.inputs) == 3:
        # A biased Gemm is eligible only inside a loop. The removed private
        # body input or Transpose frees a name distinct from the moved state.
        _add_bias_separately(node, product_name=original_rhs.name)


def orient_four_bit_weights(graph: ir.Graph, protected: Set[ir.Value]) -> None:
    """Prepare eligible fixed four-bit weights for dense inference at opset 21+."""
    if graph.opset_imports.get("", 0) < 21:
        return
    for node in list(graph):
        if _is_standard(node, _DEQUANTIZE):
            _orient(node, protected)
