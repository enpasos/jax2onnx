# jax2onnx/converter/sub_byte_loop_state.py

"""Carry sub-byte integers through ``Loop`` as bytes.

ONNX Runtime has no ``Loop`` kernel for INT4, UINT4, INT2 or UINT2 state, so a
model fails to load when a ``lax.map`` or ``lax.scan`` body reads such an array.
The loop receives the array cast to INT8 or UINT8 instead, and the body casts it
back before use. Both casts are exact, and the array itself stays unchanged.
"""

from __future__ import annotations

from typing import Final

import onnx_ir as ir

from .dequantize_placement import LAYOUT_OPS

_BYTES: Final[dict[ir.DataType, ir.DataType]] = {
    ir.DataType.INT4: ir.DataType.INT8,
    ir.DataType.UINT4: ir.DataType.UINT8,
    ir.DataType.INT2: ir.DataType.INT8,
    ir.DataType.UINT2: ir.DataType.UINT8,
}


def _names(graph: ir.Graph) -> set[str]:
    values = [*graph.inputs, *graph.initializers.values()]
    for node in graph:
        values.extend(node.outputs)
    return {value.name for value in values if value.name is not None}


def _fresh(graph: ir.Graph, base: str) -> str:
    taken, name, suffix = _names(graph), base, 1
    while name in taken:
        name, suffix = f"{base}_{suffix}", suffix + 1
    return name


def _cast(graph: ir.Graph, value: ir.Value, to: ir.DataType, name: str) -> ir.Node:
    return ir.Node(
        "",
        "Cast",
        inputs=[value],
        attributes=[ir.AttrInt64("to", int(to))],
        outputs=[
            ir.Value(
                name=_fresh(graph, name), type=ir.TensorType(to), shape=value.shape
            )
        ],
    )


def _redirect(value: ir.Value, replacement: ir.Value) -> None:
    """Let every reader of ``value`` read ``replacement``, the graph outputs too."""
    for reader, index in list(value.uses()):
        if reader is not replacement.producer():
            reader.replace_input_with(index, replacement)
    graph = value.graph
    if graph is not None and value.is_graph_output():
        for position, output in enumerate(graph.outputs):
            if output is value:
                graph.outputs[position] = replacement


def _narrow_in_body(
    body: ir.Graph, state: ir.Value, narrow: ir.DataType, wide: ir.DataType
) -> None:
    """Cast the byte ``state`` back for its readers, after rearranging it.

    A layout operator, such as the ``Gather`` that takes one step of a scanned
    sequence, reads the bytes, so that only the step is cast back.
    """
    first = body[0] if len(body) else None
    full: ir.Node | None = None
    for reader, index in list(state.uses()):
        if (
            reader.graph is body
            and index == 0
            and reader.domain == ""
            and reader.op_type in LAYOUT_OPS
            and len(reader.outputs) == 1
        ):
            # Layout operators keep the element type of their data.
            result = reader.outputs[0]
            result.type = ir.TensorType(wide)
            cast = _cast(body, result, narrow, f"{result.name or 'step'}_codes")
            body.insert_after(reader, cast)
            _redirect(result, cast.outputs[0])
            continue
        if full is None:
            full = _cast(body, state, narrow, f"{state.name}_codes")
            if first is None:
                body.append(full)
            else:
                body.insert_before(first, full)
        reader.replace_input_with(index, full.outputs[0])


def _carry_as_bytes(loop: ir.Node, position: int) -> None:
    graph = loop.graph
    outer = loop.inputs[position]
    assert graph is not None and outer is not None and outer.dtype is not None
    narrow, wide = outer.dtype, _BYTES[outer.dtype]
    body = loop.attributes["body"].as_graph()
    state, carried = body.inputs[position], body.outputs[position - 1]
    final = loop.outputs[position - 2]

    widened = _cast(graph, outer, wide, f"{outer.name or 'loop_codes'}_bytes")
    graph.insert_before(loop, widened)
    loop.replace_input_with(position, widened.outputs[0])

    hand_on = carried.producer()
    passes_on = carried is state or (
        hand_on is not None
        and hand_on.op_type == "Identity"
        and hand_on.inputs[0] is state
    )
    state.type = ir.TensorType(wide)
    if passes_on:
        # The body hands the bytes on unchanged.
        carried.type = ir.TensorType(wide)
        if hand_on is not None and carried is not state:
            uses = [use for use in state.uses() if use[0] is not hand_on]
        else:
            uses = list(state.uses())
        if uses:
            _narrow_in_body(body, state, narrow, wide)
            if hand_on is not None and carried is not state:
                # Keep the hand-on reading the bytes.
                hand_on.replace_input_with(0, state)
    else:
        _narrow_in_body(body, state, narrow, wide)
        back = _cast(body, carried, wide, f"{carried.name or 'carried'}_bytes")
        body.append(back)
        body.outputs[position - 1] = back.outputs[0]

    final.type = ir.TensorType(wide)
    if final.uses() or final.is_graph_output():
        name = final.name or "loop_codes"
        final.name = _fresh(graph, f"{name}_bytes")
        restored = _cast(graph, final, narrow, name)
        graph.insert_after(loop, restored)
        _redirect(final, restored.outputs[0])


def carry_sub_byte_loop_state_as_bytes(graph: ir.Graph) -> None:
    """Pass INT4, UINT4, INT2 and UINT2 loop state as INT8 or UINT8.

    Nested graphs are rewritten too.
    """
    for loop in list(ir.traversal.RecursiveGraphIterator(graph)):
        if loop.op_type != "Loop" or loop.domain != "" or "body" not in loop.attributes:
            continue
        for position in range(2, len(loop.inputs)):
            value = loop.inputs[position]
            if value is not None and value.dtype in _BYTES:
                _carry_as_bytes(loop, position)
