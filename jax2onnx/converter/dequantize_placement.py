# jax2onnx/converter/dequantize_placement.py

"""Keep ``DequantizeLinear`` next to the operator that consumes its result.

An engine runs a quantized operator on integers only when ``DequantizeLinear``
feeds it directly. A traced JAX program separates the two in two ways, and both
rewrites below are exact.

A layout operator in between, as in ``DequantizeLinear -> Transpose -> MatMul``,
moves above the whole ``QuantizeLinear -> DequantizeLinear`` pair of an
activation, or onto the integer codes of a weight. ONNX Runtime reorders such
nodes itself, and from 1.27 that reordering makes it reject INT8 models at opset
21 and newer (see "ONNX Runtime kernel gaps" in the dependency guide). The pair
stays adjacent because ONNX Runtime only converts adjacent INT8 pairs to the
UINT8 form that its default integer kernels require.

A pair that several operators read stays where it is, and the layout operator
gets a pair of its own below it. Above the pair it would read the float source
next to ``QuantizeLinear``, and an engine runs the operator that produced the
source on integers only while ``QuantizeLinear`` is its single reader.

A convolution runs on integers only when ``QuantizeLinear`` reads its result
directly. Where layout operators separate the two, as in ``Conv -> Transpose ->
Reshape -> QuantizeLinear``, the result gets a pair of its own in front of them.
The values that reach the original ``QuantizeLinear`` are then already on its
grid.

A value that is dequantized before a ``Loop`` enters the body as a float, and no
engine fuses across that boundary. When the body hands such an input on
unchanged, it dequantizes the input itself: it receives the codes of a weight in
place of the float kernel, and it quantizes an activation again, which returns
the same values.

A quantizer inside a traced body closes over its scale and zero point, which
then reach the body as loop inputs. The body gets them as constants instead, so
that the rewrite above also applies to a loop inside that body.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import onnx_ir as ir

from .optimizer_graph_utils import consumers_in_graph

# Operators that move the elements of their first input without changing them.
LAYOUT_OPS: Final = frozenset(
    {"Gather", "Reshape", "Slice", "Squeeze", "Transpose", "Unsqueeze"}
)
_QUANTIZE: Final = frozenset({"QuantizeLinear"})
_DEQUANTIZE: Final = frozenset({"DequantizeLinear"})
_PAD: Final = frozenset({"Pad"})
_CAST: Final = frozenset({"Cast"})
_IDENTITY: Final = frozenset({"Identity"})
_GEMM: Final = frozenset({"Gemm"})
_CONV: Final = frozenset({"Conv"})
_CONSTANT: Final = frozenset({"Constant"})
# Code types that every version of the layout operators accepts.
_CODE_DTYPES: Final = frozenset(
    {
        ir.DataType.INT8,
        ir.DataType.UINT8,
        ir.DataType.INT16,
        ir.DataType.UINT16,
    }
)


def _is_standard(node: ir.Node, op_types: frozenset[str]) -> bool:
    return (
        node.op_type in op_types
        and node.domain == ""
        and not node.overload
        and len(node.outputs) == 1
        and not any(attribute.is_ref() for attribute in node.attributes.values())
    )


def _pads_with_zeros(node: ir.Node) -> bool:
    if (
        not _is_standard(node, _PAD)
        or node.attributes.get_string("mode", "constant") != "constant"
    ):
        return False
    # Opset 11 turned the fill value from an attribute into an optional input.
    if len(node.inputs) < 3 or node.inputs[2] is None:
        return node.attributes.get_float("value", 0.0) == 0.0
    fill = node.inputs[2]
    # A traced literal reaches the operator through a Cast, which keeps a zero.
    while (producer := fill.producer()) is not None and _is_standard(producer, _CAST):
        assert producer.inputs[0] is not None
        fill = producer.inputs[0]
    tensor = ir.convenience.get_const_tensor(fill)
    return tensor is not None and not tensor.numpy().any()


def dequantized_source(value: ir.Value | None) -> ir.Node | None:
    """Return the ``DequantizeLinear`` whose results ``value`` holds.

    Layout operators only move those results, and padding adds zeros, which the
    codes always represent.
    """
    while value is not None:
        producer = value.producer()
        if producer is None or _is_standard(producer, _DEQUANTIZE):
            return producer
        if not (_is_standard(producer, LAYOUT_OPS) or _pads_with_zeros(producer)):
            return None
        value = producer.inputs[0]
    return None


def _can_move(dequantize: ir.Node, layout: ir.Node) -> bool:
    codes, scale = dequantize.inputs[0], dequantize.inputs[1]
    moved = dequantize.outputs[0]
    if (
        codes is None
        or scale is None
        or scale.shape is None
        or codes.dtype not in _CODE_DTYPES
        or not _is_standard(layout, LAYOUT_OPS)
        or layout.inputs[0] is not moved
        or moved in layout.inputs[1:]
    ):
        return False
    if len(scale.shape) == 0:
        return True
    # A scale per channel follows its axis through a Transpose and nothing else.
    return (
        layout.op_type == "Transpose"
        and layout.attributes.get_ints("perm") is not None
        and len(scale.shape) == 1
        and not dequantize.attributes.get_int("block_size", 0)
    )


def _attributes_below(node: ir.Node, layout: ir.Node) -> list[ir.Attr]:
    """Copy the attributes of a Q/DQ node, sending a channel axis through ``layout``."""
    attributes = dict(node.attributes)
    scale = node.inputs[1]
    assert scale is not None and scale.shape is not None
    if len(scale.shape) == 1:
        perm = list(layout.attributes.get_ints("perm"))
        axis = node.attributes.get_int("axis", 1) % len(perm)
        attributes["axis"] = ir.AttrInt64("axis", perm.index(axis))
    return list(attributes.values())


def _paired_quantize(dequantize: ir.Node) -> ir.Node | None:
    """Return the QuantizeLinear that feeds ``dequantize`` with the same parameters."""
    codes = dequantize.inputs[0]
    quantize = None if codes is None else codes.producer()
    if (
        quantize is None
        or quantize.graph is not dequantize.graph
        or not _is_standard(quantize, _QUANTIZE)
        or len(quantize.inputs) != len(dequantize.inputs)
        or any(
            ours is not theirs
            for ours, theirs in zip(quantize.inputs[1:], dequantize.inputs[1:])
        )
    ):
        return None
    return quantize


def _move_below(
    dequantize: ir.Node, layout: ir.Node, *, keep_pair: bool = False
) -> ir.Node:
    """Apply ``layout`` to the source of ``dequantize`` and dequantize its result.

    With ``keep_pair`` the layout operator keeps reading the dequantized values
    and its result is quantized with the same parameters, which returns the
    codes of the pair.
    """
    graph = layout.graph
    codes = dequantize.inputs[0]
    assert graph is not None and codes is not None
    quantize = _paired_quantize(dequantize)
    source: ir.Value | None = codes if quantize is None else quantize.inputs[0]
    if keep_pair:
        source = dequantize.outputs[0]
    assert source is not None
    result = layout.outputs[0]
    # Serialization names unnamed values per graph, which collides across a
    # Loop body and its parent.
    rearranged = ir.Value(
        name=f"{result.name}_rearranged", type=source.type, shape=result.shape
    )
    nodes = [
        ir.Node(
            "",
            layout.op_type,
            inputs=[source, *layout.inputs[1:]],
            attributes=list(layout.attributes.values()),
            outputs=[rearranged],
            version=layout.version,
            name=layout.name,
            metadata_props=dict(layout.metadata_props),
        )
    ]
    new_codes = rearranged
    if quantize is not None:
        new_codes = ir.Value(
            name=f"{result.name}_codes", type=codes.type, shape=result.shape
        )
        nodes.append(
            ir.Node(
                "",
                "QuantizeLinear",
                inputs=[rearranged, *quantize.inputs[1:]],
                attributes=_attributes_below(quantize, layout),
                outputs=[new_codes],
                version=quantize.version,
                name=quantize.name,
                metadata_props=dict(quantize.metadata_props),
            )
        )
    # The new value takes over the name and metadata of the layout result, which
    # can be a graph output.
    new_result = ir.Value(
        name=result.name,
        shape=result.shape,
        type=result.type,
        metadata_props=dict(result.metadata_props),
    )
    moved_dequantize = ir.Node(
        "",
        "DequantizeLinear",
        inputs=[new_codes, *dequantize.inputs[1:]],
        attributes=_attributes_below(dequantize, layout),
        outputs=[new_result],
        version=dequantize.version,
        name=dequantize.name,
        metadata_props=dict(dequantize.metadata_props),
    )
    nodes.append(moved_dequantize)
    graph.insert_before(layout, nodes)
    ir.convenience.replace_all_uses_with(result, new_result, replace_graph_outputs=True)
    # A safe removal also releases the inputs, so that an unused pair can go.
    graph.remove(layout, safe=True)
    return moved_dequantize


def _quantized_again_below(value: ir.Value, dequantize: ir.Node) -> bool:
    """Tell whether ``value`` only reaches ``QuantizeLinear`` with the parameters of ``dequantize``.

    Layout operators may lie in between. This is the form that ``_move_below``
    leaves behind for a pair that stays, so the pass does not rewrite it again.
    """
    uses = value.uses()
    if not uses or value.is_graph_output():
        return False
    for reader, index in uses:
        if index != 0:
            return False
        if _is_standard(reader, _QUANTIZE):
            if len(reader.inputs) != len(dequantize.inputs) or any(
                ours is not theirs
                for ours, theirs in zip(reader.inputs[1:], dequantize.inputs[1:])
            ):
                return False
        elif not (
            _is_standard(reader, LAYOUT_OPS)
            and _quantized_again_below(reader.outputs[0], dequantize)
        ):
            return False
    return True


def _feeds_only(value: ir.Value, reader: ir.Node) -> bool:
    return not value.is_graph_output() and value.uses() == ((reader, 0),)


def _quantizes_a_convolution(quantize: ir.Node) -> bool:
    source = quantize.inputs[0]
    producer = None if source is None else source.producer()
    return (
        source is not None
        and producer is not None
        and _is_standard(producer, _CONV)
        and _feeds_only(source, quantize)
    )


def _quantize_next_to_convolution(quantize: ir.Node) -> None:
    """Give a convolution result behind layout operators a pair of its own.

    ``quantize`` reads the result through layout operators that have no other
    reader. Its parameters are one step per tensor, so the pair returns values
    that ``quantize`` maps back to the same codes.
    """
    dequantize = next(
        (
            reader
            for reader in quantize.outputs[0].consumers()
            if _is_standard(reader, _DEQUANTIZE)
            and _paired_quantize(reader) is quantize
        ),
        None,
    )
    value, graph = quantize.inputs[0], quantize.graph
    if (
        dequantize is None
        or value is None
        or graph is None
        or not _requantizing_returns_codes(dequantize, value)
    ):
        return
    reader, first_layout = quantize, None
    while True:
        producer = value.producer()
        if (
            producer is None
            or producer.graph is not graph
            or not _feeds_only(value, reader)
        ):
            return
        if not _is_standard(producer, LAYOUT_OPS):
            break
        source = producer.inputs[0]
        if source is None or source in producer.inputs[1:]:
            return
        reader = first_layout = producer
        value = source
    if first_layout is None or not _is_standard(producer, _CONV):
        return
    # A Function holds the scale and zero point as Constant nodes, which the
    # trace puts behind the layout operators. They move up with the pair.
    position = {node: index for index, node in enumerate(graph)}
    late_parameters = []
    for parameter in quantize.inputs[1:]:
        definition = None if parameter is None else parameter.producer()
        if (
            definition is None
            or definition.graph is not graph
            or position[definition] < position[producer]
        ):
            continue
        if not _is_standard(definition, _CONSTANT):
            return
        if definition not in late_parameters:
            late_parameters.append(definition)
    graph.remove(late_parameters)
    codes = ir.Value(
        name=f"{value.name}_codes", type=quantize.outputs[0].type, shape=value.shape
    )
    dequantized = ir.Value(
        name=f"{value.name}_dequantized", type=value.type, shape=value.shape
    )
    graph.insert_after(
        producer,
        [
            *late_parameters,
            ir.Node(
                "",
                "QuantizeLinear",
                inputs=[value, *quantize.inputs[1:]],
                attributes=list(quantize.attributes.values()),
                outputs=[codes],
                version=quantize.version,
                name=quantize.name,
            ),
            ir.Node(
                "",
                "DequantizeLinear",
                inputs=[codes, *dequantize.inputs[1:]],
                attributes=list(dequantize.attributes.values()),
                outputs=[dequantized],
                version=dequantize.version,
                name=dequantize.name,
            ),
        ],
    )
    first_layout.replace_input_with(0, dequantized)


def _remove_if_unused(node: ir.Node) -> bool:
    output = node.outputs[0]
    if output.uses() or output.is_graph_output():
        return False
    assert node.graph is not None
    node.graph.remove(node, safe=True)
    return True


def _is_loop_invariant(state: ir.Value, carried: ir.Value) -> bool:
    producer = carried.producer()
    return carried is state or (
        producer is not None
        and _is_standard(producer, _IDENTITY)
        and producer.inputs[0] is state
    )


def _readers_in_body(state: ir.Value, carried: ir.Value) -> list[tuple[ir.Node, int]]:
    """Return the uses of a loop-invariant ``state``, without the node that hands it on.

    Another ``Identity``, such as a traced ``jnp.copy``, is a reader like any
    other operator.
    """
    hand_on = carried.producer()
    return [(reader, index) for reader, index in state.uses() if reader is not hand_on]


def _constant_parameters(dequantize: ir.Node) -> list[ir.TensorProtocol] | None:
    """Return the scale and zero point of ``dequantize`` if they are constants."""
    tensors = []
    for parameter in dequantize.inputs[1:]:
        tensor = (
            None if parameter is None else ir.convenience.get_const_tensor(parameter)
        )
        if tensor is None:
            return None
        tensors.append(tensor)
    return tensors


def _body_constant(name: str, tensor: ir.TensorProtocol) -> ir.Node:
    # A body holds its own constants, like every body the converter builds.
    return ir.Node(
        "",
        "Constant",
        inputs=[],
        attributes=[ir.AttrTensor("value", tensor)],
        outputs=[
            ir.Value(
                name=name,
                type=ir.TensorType(tensor.dtype),
                shape=ir.Shape(tensor.numpy().shape),
            )
        ],
    )


def _requantizing_returns_codes(dequantize: ir.Node, state: ir.Value) -> bool:
    codes, scale = dequantize.inputs[0], dequantize.inputs[1]
    return (
        len(dequantize.inputs) == 3
        and codes is not None
        and scale is not None
        and codes.dtype in _CODE_DTYPES
        # One float32 step per tensor: rounding errors stay far below half a code.
        and scale.dtype == ir.DataType.FLOAT
        and state.dtype == ir.DataType.FLOAT
        and scale.shape is not None
        and len(scale.shape) == 0
    )


def _dequantize_in_body(
    state: ir.Value,
    carried: ir.Value,
    dequantize: ir.Node,
    parameters: list[ir.TensorProtocol],
    *,
    quantize_first: bool,
) -> list[ir.Node]:
    """Dequantize ``state`` at the start of its loop body and return its readers.

    ``state`` holds the codes of ``dequantize``, or its results, which are
    quantized first. The body hands it on unchanged as ``carried``.
    """
    body, codes_above, result_above = (
        state.graph,
        dequantize.inputs[0],
        dequantize.outputs[0],
    )
    assert body is not None and codes_above is not None
    uses = _readers_in_body(state, carried)
    nodes = [
        _body_constant(f"{state.name}_{role}", tensor)
        for role, tensor in zip(("scale", "zero_point"), parameters)
    ]
    constants = [node.outputs[0] for node in nodes]
    codes = state
    attributes = list(dequantize.attributes.values())
    if quantize_first:
        codes = ir.Value(
            name=f"{state.name}_codes", type=codes_above.type, shape=state.shape
        )
        nodes.append(
            ir.Node(
                "",
                "QuantizeLinear",
                inputs=[state, *constants],
                outputs=[codes],
                version=dequantize.version,
            )
        )
        # One step per tensor has no axis, and layout operators above the loop
        # can have moved the one that ``dequantize`` names.
        attributes = []
    dequantized = ir.Value(
        name=f"{state.name}_dequantized", type=result_above.type, shape=state.shape
    )
    nodes.append(
        ir.Node(
            "",
            "DequantizeLinear",
            inputs=[codes, *constants],
            attributes=attributes,
            outputs=[dequantized],
            version=dequantize.version,
        )
    )
    for node in nodes:
        node.name = dequantize.name
    body.insert_before(body[0], nodes)
    for consumer, index in uses:
        consumer.replace_input_with(index, dequantized)
    return [consumer for consumer, _ in uses]


def _has_float_bias_on_dequantized_operands(node: ir.Node) -> bool:
    return (
        _is_standard(node, _GEMM)
        and len(node.inputs) == 3
        and node.inputs[2] is not None
        and dequantized_source(node.inputs[2]) is None
        and node.attributes.get_float("beta", 1.0) == 1.0
        and all(dequantized_source(operand) is not None for operand in node.inputs[:2])
    )


def _add_bias_separately(gemm: ir.Node, *, product_name: str | None = None) -> None:
    """Rewrite ``Gemm(a, b, c)`` as ``Gemm(a, b) + c``.

    ONNX Runtime has no integer kernel for a ``Gemm`` with a float bias. A plugin
    avoids one with ``dense_on_dequantized_kernel``, but it lowers a loop body
    before the kernel is dequantized there.
    """
    graph, result = gemm.graph, gemm.outputs[0]
    assert graph is not None
    product = ir.Value(
        name=product_name or f"{result.name}_product",
        type=result.type,
        shape=result.shape,
    )
    # The sum takes over the name and metadata of the result, which can be a
    # graph output.
    total = ir.Value(
        name=result.name,
        shape=result.shape,
        type=result.type,
        metadata_props=dict(result.metadata_props),
    )
    graph.insert_before(
        gemm,
        [
            ir.Node(
                "",
                "Gemm",
                inputs=gemm.inputs[:2],
                attributes=[
                    attribute
                    for attribute in gemm.attributes.values()
                    if attribute.name != "beta"
                ],
                outputs=[product],
                version=gemm.version,
                name=gemm.name,
                metadata_props=dict(gemm.metadata_props),
            ),
            ir.Node(
                "",
                "Add",
                inputs=[product, gemm.inputs[2]],
                outputs=[total],
                version=gemm.version,
                name=gemm.name,
            ),
        ],
    )
    ir.convenience.replace_all_uses_with(result, total, replace_graph_outputs=True)
    graph.remove(gemm, safe=True)


def _carry_codes(
    loop: ir.Node,
    position: int,
    dequantize: ir.Node,
    parameters: list[ir.TensorProtocol],
) -> None:
    """Hand the codes of ``dequantize`` to ``loop`` and dequantize them in its body."""
    body = loop.attributes["body"].as_graph()
    state, carried = body.inputs[2 + position], body.outputs[1 + position]
    final, codes = loop.outputs[position], dequantize.inputs[0]
    assert codes is not None
    # The loop returns the state that it received.
    ir.convenience.replace_all_uses_with(final, dequantize.outputs[0])
    loop.replace_input_with(2 + position, codes)
    # Every iteration reads these codes, so the body knows their shape. ONNX
    # Runtime needs the shape of a kernel to run its Gemm on integers.
    for value in (state, carried, final):
        value.type, value.shape = codes.type, codes.shape
    readers = _dequantize_in_body(
        state, carried, dequantize, parameters, quantize_first=False
    )
    for reader in readers:
        if _has_float_bias_on_dequantized_operands(reader):
            _add_bias_separately(reader)
    _remove_if_unused(dequantize)


def _is_loop(node: ir.Node) -> bool:
    return node.op_type == "Loop" and not node.domain


def _quantizer_parameter_uses(state: ir.Value) -> list[tuple[ir.Node, int]]:
    """Return where a body reads its input ``state`` as a scale or a zero point.

    A loop in that body counts when it hands ``state`` on unchanged to such a
    reader in its own body. Other tensors that a loop closes over, such as
    kernels, are not parameters and stay loop inputs.
    """
    uses = []
    for consumer, index in state.uses():
        if _is_standard(consumer, _QUANTIZE | _DEQUANTIZE):
            if index >= 1:
                uses.append((consumer, index))
        elif _is_loop(consumer) and index >= 2:
            inner = consumer.attributes["body"].as_graph()
            if _is_loop_invariant(
                inner.inputs[index], inner.outputs[index - 1]
            ) and _quantizer_parameter_uses(inner.inputs[index]):
                uses.append((consumer, index))
    return uses


def _quantizer_parameters_as_constants(loop: ir.Node) -> None:
    """Give the body of ``loop`` the constant scales and zero points it receives."""
    body = loop.attributes["body"].as_graph()
    for outer, state, carried in zip(
        loop.inputs[2:], body.inputs[2:], body.outputs[1:]
    ):
        if (
            outer is None
            # A graph input can be overridden when the model runs.
            or outer.is_graph_input()
            or not _is_loop_invariant(state, carried)
        ):
            continue
        tensor = ir.convenience.get_const_tensor(outer)
        uses = _quantizer_parameter_uses(state)
        if tensor is None or not uses:
            continue
        constant = _body_constant(f"{state.name}_constant", tensor)
        body.insert_before(body[0], [constant])
        for consumer, index in uses:
            consumer.replace_input_with(index, constant.outputs[0])


def _codes_keep_their_shape(loop: ir.Node) -> None:
    """Give the codes that the body of ``loop`` dequantizes the shape they have outside.

    The body reads the same tensor in every iteration, and ONNX Runtime needs
    the shape of a kernel to run its product on integers.
    """
    body = loop.attributes["body"].as_graph()
    for outer, state, carried, final in zip(
        loop.inputs[2:], body.inputs[2:], body.outputs[1:], loop.outputs
    ):
        if (
            outer is None
            or outer.shape is None
            or not outer.shape.is_static()
            or not _is_loop_invariant(state, carried)
        ):
            continue
        if any(
            _is_standard(reader, _DEQUANTIZE) and index == 0
            for reader, index in state.uses()
        ):
            for value in (state, carried, final):
                value.shape = outer.shape


def dequantize_in_loop_bodies(graph: ir.Graph) -> None:
    """Dequantize loop-invariant inputs inside the ``Loop`` bodies that read them.

    An engine then finds ``DequantizeLinear`` next to the products of such an
    input and runs them on integers. The body receives the codes of a weight,
    which costs nothing: the engine reads them where it read the float kernel.
    It quantizes an activation again, because layout operators and padding can
    separate that one from its codes above the loop.

    A loop is visited before the loops in its body, so a ``DequantizeLinear``
    in a body has constant parameters by the time a loop below it needs them.
    """
    for loop in ir.traversal.RecursiveGraphIterator(graph):
        if not _is_loop(loop):
            continue
        _quantizer_parameters_as_constants(loop)
        _codes_keep_their_shape(loop)
        body = loop.attributes["body"].as_graph()
        for position, (outer, state, carried) in enumerate(
            zip(loop.inputs[2:], body.inputs[2:], body.outputs[1:])
        ):
            dequantize = dequantized_source(outer)
            if (
                dequantize is None
                or not _is_loop_invariant(state, carried)
                or not _readers_in_body(state, carried)
            ):
                continue
            parameters, codes = _constant_parameters(dequantize), dequantize.inputs[0]
            if parameters is None or codes is None:
                continue
            if _paired_quantize(dequantize) is not None:
                if _requantizing_returns_codes(dequantize, state):
                    _dequantize_in_body(
                        state, carried, dequantize, parameters, quantize_first=True
                    )
            elif (
                outer is dequantize.outputs[0]
                and codes.dtype in _CODE_DTYPES
                and not loop.outputs[position].is_graph_output()
            ):
                _carry_codes(loop, position, dequantize, parameters)


def move_dequantize_below_layout_ops(graph: ir.Graph) -> None:
    """Rewrite ``DequantizeLinear -> layout`` as ``layout -> DequantizeLinear``.

    Nested graphs are rewritten too. Nodes with other consumers stay for them.
    An activation pair with several readers stays above its layout operators,
    and so does the pair that quantizes a convolution result.
    """
    for node in list(ir.traversal.RecursiveGraphIterator(graph)):
        if _is_standard(node, _QUANTIZE):
            _quantize_next_to_convolution(node)
    pending = [
        node
        for node in ir.traversal.RecursiveGraphIterator(graph)
        if _is_standard(node, _DEQUANTIZE)
    ]
    while pending:
        dequantize = pending.pop()
        owner = dequantize.graph
        assert owner is not None
        quantize = _paired_quantize(dequantize)
        result = dequantize.outputs[0]
        # Quantizing the dequantized values again is exact under the conditions
        # of the loop rewrite. Other pairs keep moving as a whole.
        stays = (
            quantize is not None
            and (
                len(result.uses()) > 1
                or result.is_graph_output()
                or _quantizes_a_convolution(quantize)
            )
            and _requantizing_returns_codes(dequantize, result)
        )
        for layout in consumers_in_graph(owner, result):
            if not _can_move(dequantize, layout):
                continue
            if stays and _quantized_again_below(layout.outputs[0], dequantize):
                continue
            pending.append(_move_below(dequantize, layout, keep_pair=stays))
        if _remove_if_unused(dequantize) and quantize is not None:
            _remove_if_unused(quantize)


_PRODUCTS: Final = frozenset({"MatMul", "Gemm"})
# Codes that ONNX Runtime's QGemm and MatMulIntegerToFloat take.
_BYTE_CODES: Final = frozenset({ir.DataType.INT8, ir.DataType.UINT8})
_FLOAT_SCALES: Final = frozenset({ir.DataType.FLOAT, ir.DataType.FLOAT16})


def _fuses_correctly(product: ir.Node, index: int, dequantize: ir.Node) -> bool:
    """Tell whether ONNX Runtime can run ``product`` on the codes of ``dequantize``.

    Its integer kernels take one scale for the left operand and one scale per
    output column of the right one. Its fusion does not check the axis or the
    block size of ``DequantizeLinear``, and it returns wrong values for a scale
    per contracted row.
    """
    codes, scale = dequantize.inputs[0], dequantize.inputs[1]
    assert codes is not None and scale is not None and scale.shape is not None
    if len(scale.shape) == 0:
        return True
    if index != 1 or dequantize.attributes.get_int("block_size", 0) != 0:
        return False
    if codes.shape is None:
        return False
    rank = len(codes.shape)
    axis = dequantize.attributes.get_int("axis", 1)
    if not -rank <= axis < rank:
        return False
    axis %= rank
    if product.op_type == "Gemm":
        return axis == (0 if product.attributes.get_int("transB", 0) else 1)
    return rank >= 2 and axis == rank - 1


def _dequantized_apart(dequantize: ir.Node) -> ir.Value:
    """Compute the results of ``dequantize`` as offsets times scales.

    Both factors come from a ``DequantizeLinear`` with the original axis and
    block size: the codes with unit scales, and unit codes with the scales.
    Each is exact, so their product rounds once, as ``dequantize`` does.
    """
    graph = dequantize.graph
    codes, scale = dequantize.inputs[0], dequantize.inputs[1]
    result = dequantize.outputs[0]
    assert graph is not None and codes is not None and scale is not None
    assert scale.dtype is not None and scale.shape is not None
    name = result.name
    shape = tuple(scale.shape.numpy())
    constants = [
        _body_constant(
            f"{name}_unit_scale", ir.tensor(np.ones(shape, scale.dtype.numpy()))
        ),
        _body_constant(f"{name}_unit_code", ir.tensor(np.int8(1))),
        _body_constant(f"{name}_unit_zero_point", ir.tensor(np.zeros(shape, np.int8))),
    ]
    unit_scale, unit_code, unit_zero_point = (node.outputs[0] for node in constants)
    attributes = list(dequantize.attributes.values())
    codes_shape = ir.Value(
        name=f"{name}_codes_shape",
        type=ir.TensorType(ir.DataType.INT64),
        shape=ir.Shape([None if codes.shape is None else len(codes.shape)]),
    )
    unit_codes = ir.Value(
        name=f"{name}_unit_codes",
        type=ir.TensorType(ir.DataType.INT8),
        shape=codes.shape,
    )
    offsets = ir.Value(name=f"{name}_offsets", type=result.type, shape=result.shape)
    scales = ir.Value(name=f"{name}_scales", type=result.type, shape=result.shape)
    product = ir.Value(name=f"{name}_apart", type=result.type, shape=result.shape)
    nodes = [
        *constants,
        ir.Node("", "Shape", inputs=[codes], outputs=[codes_shape]),
        ir.Node("", "Expand", inputs=[unit_code, codes_shape], outputs=[unit_codes]),
        ir.Node(
            "",
            "DequantizeLinear",
            inputs=[codes, unit_scale, *dequantize.inputs[2:]],
            attributes=attributes,
            outputs=[offsets],
            version=dequantize.version,
        ),
        ir.Node(
            "",
            "DequantizeLinear",
            inputs=[unit_codes, scale, unit_zero_point],
            attributes=attributes,
            outputs=[scales],
            version=dequantize.version,
        ),
        ir.Node("", "Mul", inputs=[offsets, scales], outputs=[product]),
    ]
    for node in nodes:
        node.name = dequantize.name
    graph.insert_after(dequantize, nodes)
    return product


def dequantize_unfusable_operands_apart(graph: ir.Graph) -> None:
    """Keep products in floating point where ONNX Runtime would fuse them wrongly.

    ONNX Runtime fuses ``DequantizeLinear`` of INT8 or UINT8 codes into
    ``QGemm`` or ``MatMulIntegerToFloat`` without checking where the scales
    lie. A scale per contracted row then gives wrong values or fails at run
    time, and so do block scales and a left operand with more than one scale.
    Such an operand is dequantized as offsets times scales, which no runtime
    fuses. Nested graphs are rewritten too, and other readers keep the original.
    """
    apart: dict[ir.Node, ir.Value] = {}
    for product in list(ir.traversal.RecursiveGraphIterator(graph)):
        if product.op_type not in _PRODUCTS or product.domain != "":
            continue
        for index, operand in enumerate(product.inputs[:2]):
            dequantize = None if operand is None else operand.producer()
            if (
                dequantize is None
                or dequantize.graph is not product.graph
                or not _is_standard(dequantize, _DEQUANTIZE)
            ):
                continue
            codes, scale = dequantize.inputs[0], dequantize.inputs[1]
            if (
                codes is None
                or scale is None
                or codes.dtype not in _BYTE_CODES
                or scale.dtype not in _FLOAT_SCALES
                or scale.shape is None
                or not scale.shape.is_static()
                or _fuses_correctly(product, index, dequantize)
            ):
                continue
            if dequantize not in apart:
                apart[dequantize] = _dequantized_apart(dequantize)
            product.replace_input_with(index, apart[dequantize])
    for dequantize in apart:
        _remove_if_unused(dequantize)
