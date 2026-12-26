# tests/extra_tests/framework/test_dequantize_placement.py

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
from typing import Any, Final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnx_ir as ir
import pytest

from jax2onnx import StateInput, to_onnx
from jax2onnx.converter.dequantize_placement import (
    dequantize_in_loop_bodies,
    move_dequantize_below_layout_ops,
)
from jax2onnx.converter.four_bit_weights import orient_four_bit_weights
from jax2onnx.converter.interface_names import number_nodes
from jax2onnx.converter.ir_context import IRContext
from jax2onnx.converter.ir_optimizations import optimize_graph
from jax2onnx.plugins._qdq_utils import (
    dense_on_dequantized_kernel,
    dequantize_linear,
    quantize_linear,
)

ort: Any = pytest.importorskip("onnxruntime")

_FLOAT: Final[ir.DataType] = ir.DataType.FLOAT
_SCALE: Final[float] = 0.25
_SHAPE: Final[tuple[int, ...]] = (2, 1, 4)
# Operator, integer inputs, attributes and the NumPy function it computes on _SHAPE.
_LAYOUTS: Final[dict[str, tuple[list[list[int]], dict[str, ir.Attr], Any]]] = {
    "Transpose": (
        [],
        {"perm": ir.AttrInt64s("perm", [2, 1, 0])},
        lambda a: a.transpose(2, 1, 0),
    ),
    "Reshape": ([[4, 2]], {}, lambda a: a.reshape(4, 2)),
    "Squeeze": ([[1]], {}, lambda a: a.squeeze(1)),
    "Unsqueeze": ([[0]], {}, lambda a: a[None]),
    "Slice": ([[1], [3], [2]], {}, lambda a: a[:, :, 1:3]),
    "Gather": ([[1, 0, 1]], {}, lambda a: a[[1, 0, 1]]),
}


def _quantize(x: np.ndarray, scale: Any, zero_point: Any) -> np.ndarray:
    limits = np.iinfo(np.asarray(zero_point).dtype)
    codes = np.rint(x / scale) + zero_point
    return np.clip(codes, limits.min, limits.max).astype(limits.dtype)


def _dequantize(codes: np.ndarray, scale: Any, zero_point: Any) -> np.ndarray:
    difference = codes.astype(np.int32) - np.asarray(zero_point, np.int32)
    return (difference * np.asarray(scale, np.float32)).astype(np.float32)


def _constant_node(name: str, array: np.ndarray) -> ir.Node:
    return ir.Node(
        "",
        "Constant",
        [],
        [ir.AttrTensor("value", ir.tensor(array))],
        outputs=[
            ir.val(name, dtype=ir.DataType.from_numpy(array.dtype), shape=array.shape)
        ],
    )


class _Graph:
    """Build ``DequantizeLinear -> layout`` graphs with the production emitter."""

    def __init__(self, opset: int = 21, *, in_function: bool = False) -> None:
        self.ctx = IRContext(opset=opset)
        if in_function:
            # Constants are then Constant nodes, placed where they are first used.
            self.ctx = self.ctx.create_child_context(scope="function")
        self.builder = self.ctx.builder

    def input(self, name: str, dtype: ir.DataType, shape: tuple[int, ...]) -> ir.Value:
        value = ir.val(name, dtype=dtype, shape=shape)
        self.builder.inputs.append(value)
        return value

    def constant(self, name: str, array: Any) -> ir.Value:
        return self.builder.add_initializer_from_array(
            name=name, array=np.asarray(array)
        )

    def dequantized(
        self,
        source: ir.Value,
        scale: Any,
        zero_point: Any,
        *,
        axis: int | None = None,
    ) -> ir.Value:
        """Dequantize codes, or quantize and dequantize a float ``source``."""
        name = source.name
        scale_value = self.constant(f"{name}_scale", np.asarray(scale, np.float32))
        zero_value = self.constant(f"{name}_zero_point", zero_point)
        if source.dtype == _FLOAT:
            source = quantize_linear(
                self.ctx, source, scale_value, zero_value, axis=axis, block_size=None
            )
        return dequantize_linear(
            self.ctx,
            source,
            scale_value,
            zero_value,
            axis=axis,
            block_size=None,
            output=ir.val(f"{name}_dequantized", dtype=_FLOAT, shape=source.shape),
        )

    def layout(self, op_type: str, value: ir.Value, name: str) -> ir.Value:
        integers, attributes, function = _LAYOUTS[op_type]
        assert value.shape is not None
        shape = function(np.zeros(value.shape.numpy())).shape
        return self.builder.op(
            op_type,
            [value]
            + [
                self.builder.const_i64(f"{name}_{i}", v) for i, v in enumerate(integers)
            ],
            attributes,
            output=ir.val(name, dtype=value.dtype, shape=shape),
        )

    def model(self, *outputs: ir.Value) -> ir.Model:
        self.builder.outputs.extend(outputs)
        return self.builder.to_ir_model(name="layout", ir_version=10)

    def scan_products(
        self,
        sequence: ir.Value,
        operand: ir.Value,
        *,
        carried: str = "Identity",
        bias: np.ndarray | None = None,
        copied: bool = False,
        operand_scale: np.ndarray | None = None,
    ) -> ir.Value:
        """Loop over ``sequence`` and stack ``sequence[i] @ operand``.

        ``carried`` is the operator that hands ``sequence`` to the next iteration.
        A ``bias`` makes the product a ``Gemm`` that adds it. With ``copied``,
        the body adds the product with an ``Identity`` of ``operand``, as for a
        traced ``jnp.copy``. With ``operand_scale``, ``operand`` holds INT8 codes
        that the body dequantizes with one scale per column.
        """
        assert sequence.shape is not None and operand.shape is not None
        steps, rows = sequence.shape.numpy()[:2]
        columns = operand.shape.numpy()[1]
        iteration = ir.val("iteration", dtype=ir.DataType.INT64, shape=())
        proceed = ir.val("proceed", dtype=ir.DataType.BOOL, shape=())
        # Only the rank, as for the loop state of a traced body.
        states = [
            ir.val(
                f"{value.name}_state",
                dtype=value.dtype,
                shape=[None] * len(value.shape),
            )
            for value in (sequence, operand)
        ]
        weight, dequantized = states[1], []
        if operand_scale is not None:
            parameters = [
                _constant_node("weight_scale", operand_scale),
                _constant_node("weight_zero_point", np.zeros(columns, np.int8)),
            ]
            dequantize = ir.Node(
                "",
                "DequantizeLinear",
                [weight, *(node.outputs[0] for node in parameters)],
                [ir.AttrInt64("axis", 1)],
                outputs=[ir.val("weight", dtype=_FLOAT)],
            )
            weight, dequantized = dequantize.outputs[0], [*parameters, dequantize]
        row = ir.Node(
            "", "Gather", [states[0], iteration], outputs=[ir.val("row", dtype=_FLOAT)]
        )
        constants = [] if bias is None else [_constant_node("bias", bias)]
        product = ir.Node(
            "",
            "Gemm" if constants else "MatMul",
            [row.outputs[0], weight, *(node.outputs[0] for node in constants)],
            outputs=[ir.val("product", dtype=_FLOAT, shape=(rows, columns))],
        )
        products = [product]
        if copied:
            copy = ir.Node(
                "", "Identity", [states[1]], outputs=[ir.val("copy", dtype=_FLOAT)]
            )
            second = ir.Node(
                "",
                "MatMul",
                [row.outputs[0], copy.outputs[0]],
                outputs=[ir.val("second", dtype=_FLOAT, shape=(rows, columns))],
            )
            total = ir.Node(
                "",
                "Add",
                [product.outputs[0], second.outputs[0]],
                outputs=[ir.val("total", dtype=_FLOAT, shape=(rows, columns))],
            )
            products += [copy, second, total]
        handed_on = [
            ir.Node(
                "",
                op_type,
                [value],
                outputs=[ir.val(f"{value.name}_out", dtype=value.dtype)],
            )
            for value, op_type in zip(
                (proceed, *states), ("Identity", carried, "Identity")
            )
        ]
        body = ir.Graph(
            [iteration, proceed, *states],
            [*(node.outputs[0] for node in handed_on), products[-1].outputs[0]],
            nodes=[*constants, *dequantized, row, *products, *handed_on],
            name="body",
        )
        results = self.builder.op_multi_out(
            "Loop",
            [
                self.constant("trip_count", np.int64(steps)),
                self.constant("condition", np.bool_(True)),
                sequence,
                operand,
            ],
            {"body": ir.AttrGraph("body", body)},
            outputs=[
                ir.val("sequence_end", dtype=_FLOAT, shape=sequence.shape),
                ir.val("operand_end", dtype=operand.dtype, shape=operand.shape),
                ir.val("products", dtype=_FLOAT, shape=(steps, rows, columns)),
            ],
        )
        return results[2]


def _op_types(graph: ir.Graph) -> list[str]:
    return [node.op_type for node in graph]


def _producer_types(graph: ir.Graph, op_type: str) -> list[str | None]:
    """Return what produces the first input of each ``op_type`` node."""
    producers = []
    for node in graph:
        if node.op_type == op_type:
            assert node.inputs[0] is not None
            producer = node.inputs[0].producer()
            producers.append(None if producer is None else producer.op_type)
    return producers


def _loop_body(graph: ir.Graph) -> ir.Graph:
    (loop,) = [node for node in graph if node.op_type == "Loop"]
    return loop.attributes["body"].as_graph()


def _run(
    model: ir.Model,
    feeds: dict[str, np.ndarray],
    *,
    optimized_path: Path | None = None,
) -> list[np.ndarray]:
    """Run with default optimizations when a path for the optimized model is given."""
    number_nodes(model)
    proto = ir.to_proto(model)
    onnx.checker.check_model(proto, full_check=True)
    options = ort.SessionOptions()
    if optimized_path is None:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    else:
        options.optimized_model_filepath = str(optimized_path)
    session = ort.InferenceSession(
        proto.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    results: list[np.ndarray] = session.run(None, feeds)
    return results


def _values(seed: int, shape: tuple[int, ...]) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-40.0, 40.0, shape).astype(np.float32)


@pytest.mark.parametrize("zero_point", [np.int8(3), np.uint8(128), np.int16(-7)])
@pytest.mark.parametrize("op_type", sorted(_LAYOUTS))
def test_layout_moves_above_an_activation_pair(
    op_type: str, zero_point: np.generic, tmp_path: Path
) -> None:
    graph = _Graph()
    x = graph.input("x", _FLOAT, _SHAPE)
    result = graph.layout(op_type, graph.dequantized(x, _SCALE, zero_point), "y")
    model = graph.model(result)

    optimize_graph(model)

    assert _op_types(model.graph) == [op_type, "QuantizeLinear", "DequantizeLinear"]
    (output,) = model.graph.outputs
    assert (output.name, output.dtype) == ("y", _FLOAT)
    values = _values(0, _SHAPE)
    expected = _LAYOUTS[op_type][2](
        _dequantize(_quantize(values, _SCALE, zero_point), _SCALE, zero_point)
    )
    np.testing.assert_array_equal(_run(model, {"x": values})[0], expected)
    # ONNX Runtime 1.27 to 1.32 rejects the unmoved INT8 form at this opset.
    np.testing.assert_array_equal(
        _run(model, {"x": values}, optimized_path=tmp_path / "optimized.onnx")[0],
        expected,
    )


def test_weight_codes_are_rearranged_and_keep_their_channel_axis() -> None:
    scale = np.array([0.5, 0.25, 2.0, 1.0], np.float32)
    graph = _Graph()
    codes = graph.input("codes", ir.DataType.INT8, _SHAPE)
    weight = graph.dequantized(codes, scale, np.zeros(4, np.int8), axis=2)
    model = graph.model(graph.layout("Transpose", weight, "y"))

    move_dequantize_below_layout_ops(model.graph)

    transpose, dequantize = model.graph
    assert (transpose.op_type, dequantize.op_type) == ("Transpose", "DequantizeLinear")
    assert transpose.outputs[0].dtype == ir.DataType.INT8
    assert dequantize.attributes.get_int("axis") == 0
    values = np.random.default_rng(0).integers(-128, 128, _SHAPE, dtype=np.int8)
    np.testing.assert_array_equal(
        _run(model, {"codes": values})[0],
        (values.astype(np.float32) * scale).transpose(2, 1, 0),
    )


def test_chained_layouts_all_move() -> None:
    graph = _Graph()
    x = graph.input("x", _FLOAT, _SHAPE)
    squeezed = graph.layout("Squeeze", graph.dequantized(x, _SCALE, np.int8(0)), "s")
    model = graph.model(graph.layout("Unsqueeze", squeezed, "y"))

    move_dequantize_below_layout_ops(model.graph)

    assert _op_types(model.graph) == [
        "Squeeze",
        "Unsqueeze",
        "QuantizeLinear",
        "DequantizeLinear",
    ]
    values = _values(1, _SHAPE)
    expected = _dequantize(_quantize(values, _SCALE, np.int8(0)), _SCALE, np.int8(0))
    np.testing.assert_array_equal(
        _run(model, {"x": values})[0], expected.squeeze(1)[None]
    )


def test_pair_with_another_consumer_stays_above_the_layout() -> None:
    graph = _Graph()
    x = graph.input("x", _FLOAT, _SHAPE)
    dequantized = graph.dequantized(x, _SCALE, np.int8(0))
    model = graph.model(graph.layout("Reshape", dequantized, "y"), dequantized)

    move_dequantize_below_layout_ops(model.graph)

    expected_ops = [
        "QuantizeLinear",
        "DequantizeLinear",
        "Reshape",
        "QuantizeLinear",
        "DequantizeLinear",
    ]
    assert _op_types(model.graph) == expected_ops
    # Above the pair it would be a second reader of the float source.
    assert _producer_types(model.graph, "Reshape") == ["DequantizeLinear"]
    values = _values(2, _SHAPE)
    expected = _dequantize(_quantize(values, _SCALE, np.int8(0)), _SCALE, np.int8(0))
    reshaped, kept = _run(model, {"x": values})
    np.testing.assert_array_equal(reshaped, expected.reshape(4, 2))
    np.testing.assert_array_equal(kept, expected)

    move_dequantize_below_layout_ops(model.graph)

    assert _op_types(model.graph) == expected_ops


def test_chained_layouts_below_a_pair_that_stays_share_one_new_pair() -> None:
    graph = _Graph()
    x = graph.input("x", _FLOAT, _SHAPE)
    dequantized = graph.dequantized(x, _SCALE, np.uint8(128))
    squeezed = graph.layout("Squeeze", dequantized, "s")
    model = graph.model(graph.layout("Unsqueeze", squeezed, "y"), dequantized)

    move_dequantize_below_layout_ops(model.graph)

    expected_ops = [
        "QuantizeLinear",
        "DequantizeLinear",
        "Squeeze",
        "Unsqueeze",
        "QuantizeLinear",
        "DequantizeLinear",
    ]
    assert _op_types(model.graph) == expected_ops
    assert _producer_types(model.graph, "Squeeze") == ["DequantizeLinear"]
    values = _values(5, _SHAPE)
    expected = _dequantize(
        _quantize(values, _SCALE, np.uint8(128)), _SCALE, np.uint8(128)
    )
    moved, kept = _run(model, {"x": values})
    np.testing.assert_array_equal(moved, expected.squeeze(1)[None])
    np.testing.assert_array_equal(kept, expected)

    move_dequantize_below_layout_ops(model.graph)

    assert _op_types(model.graph) == expected_ops


def test_convolution_keeps_its_integer_kernel_when_its_result_has_two_readers(
    tmp_path: Path,
) -> None:
    result_scale, zero_point = 0.75, np.uint8(128)
    kernel_codes = np.array([[[3]]], np.int8)
    graph = _Graph()
    x = graph.dequantized(graph.input("x", _FLOAT, _SHAPE), _SCALE, zero_point)
    kernel = graph.dequantized(graph.constant("kernel", kernel_codes), 0.5, np.int8(0))
    convolved = graph.builder.op(
        "Conv", [x, kernel], output=ir.val("convolved", dtype=_FLOAT, shape=_SHAPE)
    )
    quantized = graph.dequantized(convolved, result_scale, zero_point)
    # A normalization layer reads the same values next to its reshape.
    other = graph.builder.op(
        "ReduceMean",
        [quantized],
        output=ir.val("other", dtype=_FLOAT, shape=(1, 1, 1)),
    )
    model = graph.model(graph.layout("Reshape", quantized, "y"), other)

    optimize_graph(model)

    values = _values(6, _SHAPE)
    product = _dequantize(_quantize(values, _SCALE, zero_point), _SCALE, zero_point)
    product = product * (kernel_codes.item() * np.float32(0.5))
    expected = _dequantize(
        _quantize(product, result_scale, zero_point), result_scale, zero_point
    ).reshape(4, 2)
    np.testing.assert_array_equal(_run(model, {"x": values})[0], expected)
    optimized = tmp_path / "optimized.onnx"
    # The integer kernel may round a tie to the other neighbouring code.
    np.testing.assert_allclose(
        _run(model, {"x": values}, optimized_path=optimized)[0],
        expected,
        atol=result_scale,
    )
    assert "QLinearConv" in {node.op_type for node in onnx.load(optimized).graph.node}


def test_convolution_result_is_quantized_before_its_layout_operators(
    tmp_path: Path,
) -> None:
    result_scale, zero_point = 0.75, np.uint8(128)
    kernel_codes = np.array([[[3]]], np.int8)
    graph = _Graph()
    x = graph.dequantized(graph.input("x", _FLOAT, _SHAPE), _SCALE, zero_point)
    kernel = graph.dequantized(graph.constant("kernel", kernel_codes), 0.5, np.int8(0))
    convolved = graph.builder.op(
        "Conv", [x, kernel], output=ir.val("convolved", dtype=_FLOAT, shape=_SHAPE)
    )
    # A mapped convolution restores its axes before the result is quantized.
    rearranged = graph.layout(
        "Reshape", graph.layout("Transpose", convolved, "moved"), "flat"
    )
    quantized = graph.dequantized(rearranged, result_scale, zero_point)
    model = graph.model(
        graph.builder.op(
            "Relu", [quantized], output=ir.val("y", dtype=_FLOAT, shape=(4, 2))
        )
    )

    optimize_graph(model)

    assert _producer_types(model.graph, "QuantizeLinear") == [None, "Conv", "Reshape"]
    assert _producer_types(model.graph, "Transpose") == ["DequantizeLinear"]
    before = _op_types(model.graph)
    move_dequantize_below_layout_ops(model.graph)
    assert _op_types(model.graph) == before

    values = _values(7, _SHAPE)
    product = _dequantize(_quantize(values, _SCALE, zero_point), _SCALE, zero_point)
    product = product * (kernel_codes.item() * np.float32(0.5))
    expected = _dequantize(
        _quantize(product, result_scale, zero_point), result_scale, zero_point
    )
    expected = np.maximum(expected.transpose(2, 1, 0).reshape(4, 2), 0.0)
    np.testing.assert_array_equal(_run(model, {"x": values})[0], expected)
    optimized = tmp_path / "optimized.onnx"
    # The integer kernel may round a tie to the other neighbouring code.
    np.testing.assert_allclose(
        _run(model, {"x": values}, optimized_path=optimized)[0],
        expected,
        atol=result_scale,
    )
    kernels = {node.op_type for node in onnx.load(optimized).graph.node}
    assert "QLinearConv" in kernels and "Conv" not in kernels


def test_quantizer_constants_of_a_function_move_up_with_the_pair() -> None:
    result_scale, zero_point = 0.75, np.uint8(128)
    graph = _Graph(in_function=True)
    kernel = graph.dequantized(
        graph.constant("kernel", np.array([[[3]]], np.int8)), 0.5, np.int8(0)
    )
    convolved = graph.builder.op(
        "Conv",
        [graph.input("x", _FLOAT, _SHAPE), kernel],
        output=ir.val("convolved", dtype=_FLOAT, shape=_SHAPE),
    )
    model = graph.model(
        graph.dequantized(
            graph.layout("Transpose", convolved, "moved"), result_scale, zero_point
        )
    )

    move_dequantize_below_layout_ops(model.graph)

    assert _producer_types(model.graph, "QuantizeLinear") == ["Conv", "Transpose"]
    values = _values(7, _SHAPE)
    codes = _quantize(values * np.float32(1.5), result_scale, zero_point)
    expected = _dequantize(codes, result_scale, zero_point).transpose(2, 1, 0)
    # The checker rejects a node that reads a constant defined after it.
    np.testing.assert_array_equal(_run(model, {"x": values})[0], expected)


def test_convolution_with_another_reader_keeps_its_float_result() -> None:
    graph = _Graph()
    x = graph.dequantized(graph.input("x", _FLOAT, _SHAPE), _SCALE, np.uint8(128))
    kernel = graph.dequantized(
        graph.constant("kernel", np.array([[[3]]], np.int8)), 0.5, np.int8(0)
    )
    convolved = graph.builder.op(
        "Conv", [x, kernel], output=ir.val("convolved", dtype=_FLOAT, shape=_SHAPE)
    )
    quantized = graph.dequantized(
        graph.layout("Transpose", convolved, "moved"), 0.75, np.uint8(128)
    )
    model = graph.model(quantized, convolved)

    move_dequantize_below_layout_ops(model.graph)

    assert _producer_types(model.graph, "QuantizeLinear") == [None, "Transpose"]
    assert _producer_types(model.graph, "Transpose") == ["Conv"]


def _channel_scale_before_reshape(graph: _Graph) -> ir.Value:
    codes = graph.input("codes", ir.DataType.INT8, _SHAPE)
    scale = np.array([0.5, 0.25, 2.0, 1.0], np.float32)
    return graph.dequantized(codes, scale, np.zeros(4, np.int8), axis=2)


def _int4_codes(graph: _Graph) -> ir.Value:
    codes = graph.input("codes", ir.DataType.INT4, _SHAPE)
    return graph.dequantized(codes, _SCALE, np.zeros((), ir.DataType.INT4.numpy()))


@pytest.mark.parametrize(
    "dequantized",
    [_channel_scale_before_reshape, _int4_codes],
    ids=["channel scale before Reshape", "codes below 8 bits"],
)
def test_leaves_what_it_cannot_move(dequantized: Callable[[_Graph], ir.Value]) -> None:
    graph = _Graph()
    model = graph.model(graph.layout("Reshape", dequantized(graph), "y"))

    move_dequantize_below_layout_ops(model.graph)

    assert _op_types(model.graph) == ["DequantizeLinear", "Reshape"]


@pytest.mark.parametrize(
    ("lhs_zero_point", "rhs_zero_point"),
    [
        (np.int8(0), np.int8(0)),
        (np.uint8(128), np.int8(0)),
        (np.int8(0), np.uint8(128)),
    ],
)
def test_transposed_operand_reaches_an_integer_kernel_in_a_default_session(
    lhs_zero_point: np.generic, rhs_zero_point: np.generic, tmp_path: Path
) -> None:
    graph = _Graph()
    lhs = graph.dequantized(graph.input("a", _FLOAT, (2, 3, 8)), _SCALE, lhs_zero_point)
    rhs = graph.dequantized(graph.input("b", _FLOAT, (4, 8, 2)), _SCALE, rhs_zero_point)
    transposed = graph.layout("Transpose", rhs, "b_transposed")
    product = graph.builder.op(
        "MatMul", [lhs, transposed], output=ir.val("y", dtype=_FLOAT, shape=(2, 3, 4))
    )
    model = graph.model(product)

    optimize_graph(model)

    feeds = {"a": _values(3, (2, 3, 8)), "b": _values(4, (4, 8, 2))}
    a, b = (
        _dequantize(_quantize(feeds[name], _SCALE, zero_point), _SCALE, zero_point)
        for name, zero_point in (("a", lhs_zero_point), ("b", rhs_zero_point))
    )
    expected = a @ b.transpose(2, 1, 0)
    np.testing.assert_allclose(_run(model, feeds)[0], expected, rtol=1e-6)
    optimized = tmp_path / "optimized.onnx"
    np.testing.assert_allclose(
        _run(model, feeds, optimized_path=optimized)[0], expected, rtol=1e-5
    )
    assert "MatMulIntegerToFloat" in {
        node.op_type for node in onnx.load(optimized).graph.node
    }


@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("opset", [20, 21])
def test_dequantized_kernel_applies_to_a_quantized_vector_in_a_default_session(
    use_bias: bool, opset: int, tmp_path: Path
) -> None:
    codes = np.array([[3, -5, 7, 2], [-60, 11, 0, 64], [1, 1, -1, -1]], np.int8)
    kernel_scale, bias = np.float32([0.5, 0.25, 1.0]), np.float32([1.0, -2.0, 0.5])
    graph = _Graph(opset)
    x = graph.dequantized(graph.input("x", _FLOAT, (4,)), _SCALE, np.int8(0))
    kernel = graph.dequantized(
        graph.constant("codes", codes), kernel_scale, np.zeros(3, np.int8), axis=0
    )
    model = graph.model(
        dense_on_dequantized_kernel(
            graph.ctx,
            x,
            kernel,
            graph.constant("bias", bias) if use_bias else None,
            kernel_is_out_in=True,
            output=ir.val("y", dtype=_FLOAT, shape=(3,)),
        )
    )

    optimize_graph(model)

    # From opset 21, ONNX Runtime 1.27 to 1.32 fails on a Reshape below an INT8
    # pair, and it adds one itself when a vector reaches a MatMul.
    assert _producer_types(model.graph, "QuantizeLinear") == ["Reshape"]
    values = np.float32([1.3, -2.6, 0.7, 40.0])
    activation = _dequantize(_quantize(values, _SCALE, np.int8(0)), _SCALE, np.int8(0))
    expected = (codes * kernel_scale[:, None]).astype(np.float32) @ activation
    if use_bias:
        expected = expected + bias
    np.testing.assert_array_equal(_run(model, {"x": values})[0], expected)
    optimized = tmp_path / "optimized.onnx"
    np.testing.assert_allclose(
        _run(model, {"x": values}, optimized_path=optimized)[0], expected, rtol=1e-6
    )
    assert "QGemm" in {node.op_type for node in onnx.load(optimized).graph.node}


_SEQUENCE_SHAPE: Final[tuple[int, ...]] = (3, 2, 8)
_OPERAND_SHAPE: Final[tuple[int, ...]] = (8, 4)
_ZERO_POINT: Final[np.int8] = np.int8(5)


def _pad_first_axis(graph: _Graph, value: ir.Value, fill: float | None) -> ir.Value:
    """Append one row of ``fill``, or of the default fill value for ``None``.

    The fill value is a Cast of a float64 constant, as for a traced literal.
    """
    assert value.shape is not None
    rows, *rest = value.shape.numpy()
    pads = [0] * len(rest) + [0, 1] + [0] * len(rest)
    inputs = [value, graph.builder.const_i64("pads", pads)]
    if fill is not None:
        inputs.append(
            graph.builder.op(
                "Cast",
                [graph.constant("fill", np.float64(fill))],
                {"to": ir.AttrInt64("to", _FLOAT.value)},
                output=ir.val("fill_float32", dtype=_FLOAT, shape=()),
            )
        )
    return graph.builder.op(
        "Pad", inputs, output=ir.val("padded", dtype=_FLOAT, shape=(rows + 1, *rest))
    )


@pytest.mark.parametrize(
    "fill", ["unpadded", None, 0.0], ids=["direct", "default fill", "zero fill"]
)
def test_operands_quantized_before_a_loop_reach_an_integer_kernel_in_its_body(
    fill: Any, tmp_path: Path
) -> None:
    graph = _Graph()
    sequence = graph.dequantized(
        graph.input("a", _FLOAT, _SEQUENCE_SHAPE), _SCALE, _ZERO_POINT
    )
    if fill != "unpadded":
        sequence = _pad_first_axis(graph, sequence, fill)
    operand = graph.dequantized(
        graph.input("b", _FLOAT, _OPERAND_SHAPE), _SCALE, np.uint8(128)
    )
    model = graph.model(graph.scan_products(sequence, operand))

    optimize_graph(model)

    assert _op_types(_loop_body(model.graph))[:6] == [
        "QuantizeLinear",
        "DequantizeLinear",
        "Gather",
        "QuantizeLinear",
        "DequantizeLinear",
        "MatMul",
    ]
    feeds = {"a": _values(5, _SEQUENCE_SHAPE), "b": _values(6, _OPERAND_SHAPE)}
    a = _dequantize(_quantize(feeds["a"], _SCALE, _ZERO_POINT), _SCALE, _ZERO_POINT)
    b = _dequantize(_quantize(feeds["b"], _SCALE, np.uint8(128)), _SCALE, np.uint8(128))
    if fill != "unpadded":
        a = np.concatenate([a, np.zeros((1, *a.shape[1:]), np.float32)])
    np.testing.assert_array_equal(_run(model, feeds)[0], a @ b)
    optimized = tmp_path / "optimized.onnx"
    np.testing.assert_allclose(
        _run(model, feeds, optimized_path=optimized)[0], a @ b, rtol=1e-5
    )
    (loop,) = [n for n in onnx.load(optimized).graph.node if n.op_type == "Loop"]
    (body,) = [a.g for a in loop.attribute if a.name == "body"]
    assert "MatMulIntegerToFloat" in {node.op_type for node in body.node}


_KERNEL_SCALES: Final[np.ndarray] = np.float32([0.25, 0.5, 1.0, 2.0])


@pytest.mark.parametrize(
    ("bias", "kernel"),
    [
        (None, "MatMulIntegerToFloat"),
        (np.float32([1.0, -2.0, 0.5, 4.0]), "QGemm"),
    ],
    ids=["product", "product with a bias"],
)
def test_weights_dequantized_before_a_loop_reach_an_integer_kernel_in_its_body(
    bias: np.ndarray | None, kernel: str, tmp_path: Path
) -> None:
    graph = _Graph()
    sequence = graph.dequantized(
        graph.input("a", _FLOAT, _SEQUENCE_SHAPE), _SCALE, _ZERO_POINT
    )
    # ONNX Runtime's kernels for x86 CPUs without VNNI overflow on larger codes,
    # and it cannot convert a kernel that the body receives as an input.
    codes = np.random.default_rng(7).integers(-64, 65, _OPERAND_SHAPE)
    weight = graph.dequantized(
        graph.constant("codes", codes.astype(np.int8)),
        _KERNEL_SCALES,
        np.zeros(4, np.int8),
        axis=1,
    )
    model = graph.model(graph.scan_products(sequence, weight, bias=bias))

    optimize_graph(model)

    (loop,) = [node for node in model.graph if node.op_type == "Loop"]
    # The loop carries the codes, and only the activation is dequantized above it.
    assert [value.name for value in loop.inputs[2:]] == ["a_dequantized", "codes"]
    assert _op_types(model.graph).count("DequantizeLinear") == 1
    body = _loop_body(model.graph)
    (product,) = [node for node in body if node.op_type in ("MatMul", "Gemm")]
    activation, weight = (operand.producer() for operand in product.inputs)
    assert activation.op_type == weight.op_type == "DequantizeLinear"
    assert weight.inputs[0] is body.inputs[3]
    assert body.inputs[3].dtype == ir.DataType.INT8
    assert body.inputs[3].shape == ir.Shape(_OPERAND_SHAPE)
    # ONNX Runtime has no integer kernel for a Gemm with a float bias.
    assert [node.op_type for node in product.outputs[0].consumers()] == (
        [] if bias is None else ["Add"]
    )
    feeds = {"a": _values(5, _SEQUENCE_SHAPE)}
    a = _dequantize(_quantize(feeds["a"], _SCALE, _ZERO_POINT), _SCALE, _ZERO_POINT)
    expected = a @ (codes * _KERNEL_SCALES).astype(np.float32)
    if bias is not None:
        expected = expected + bias
    np.testing.assert_array_equal(_run(model, feeds)[0], expected)
    optimized = tmp_path / "optimized.onnx"
    np.testing.assert_allclose(
        _run(model, feeds, optimized_path=optimized)[0], expected, rtol=1e-5
    )
    (fused_loop,) = [n for n in onnx.load(optimized).graph.node if n.op_type == "Loop"]
    (fused_body,) = [a.g for a in fused_loop.attribute if a.name == "body"]
    assert kernel in {node.op_type for node in fused_body.node}


@pytest.mark.parametrize("copied", [False, True])
def test_four_bit_loop_bias_keeps_the_kernel_name_unique(copied: bool) -> None:
    graph = _Graph()
    sequence = graph.input("a", _FLOAT, _SEQUENCE_SHAPE)
    codes = np.arange(64, dtype=np.int8).reshape(8, 8) % 16 - 8
    # This fixed state name is also the default name for the unbiased product.
    name = "product_product"
    weight = graph.dequantized(
        graph.constant(name, codes.astype(ir.DataType.INT4.numpy())),
        _SCALE,
        np.zeros((), ir.DataType.INT4.numpy()),
    )
    bias = np.arange(8, dtype=np.float32)
    model = graph.model(graph.scan_products(sequence, weight, bias=bias, copied=copied))
    body = _loop_body(model.graph)
    (gemm,) = [node for node in body if node.op_type == "Gemm"]
    gemm.attributes["transB"] = ir.AttrInt64("transB", 1)

    orient_four_bit_weights(model.graph, set())

    assert (name in body.initializers) == (not copied)
    assert (name in model.graph.initializers) == copied
    x = np.arange(48, dtype=np.float32).reshape(_SEQUENCE_SHAPE)
    decoded = codes.astype(np.float32) * _SCALE
    expected = x @ decoded.T + bias
    if copied:
        expected += x @ decoded
    np.testing.assert_array_equal(_run(model, {"a": x})[0], expected)


@pytest.mark.parametrize("permit", [False, True])
def test_nested_loop_uses_a_single_fixed_four_bit_kernel(
    permit: bool, tmp_path: Path
) -> None:
    export_ops = pytest.importorskip("lignax.export_ops")
    linear = eqx.nn.Linear(128, 32, dtype=jnp.float32, key=jax.random.key(42))
    codes = (jnp.arange(4096, dtype=jnp.int32).reshape(32, 128) % 16 - 8).astype(
        jnp.int4
    )
    scale = jnp.full((32,), 0.01, dtype=jnp.float32)

    def apply(codes: jax.Array, x: jax.Array) -> jax.Array:
        weight = export_ops.dequantize_linear(
            codes,
            scale,
            None,
            axis=0,
            block_size=None,
            out_dtype="float32",
        )
        layer = eqx.tree_at(lambda m: m.weight, linear, weight)
        return jax.lax.map(lambda batch: jax.lax.map(jax.vmap(layer), batch), x)

    x = _values(0, (2, 3, 5, 128))
    with export_ops.lowering_context(mode="qdq"):
        model = to_onnx(
            jax.tree_util.Partial(apply, codes),
            [x],
            state=[
                StateInput(
                    codes, "codes", overridable=False, allow_layout_change=permit
                )
            ],
            return_mode="ir",
            opset=21,
        )
    outer = _loop_body(model.graph)
    inner = _loop_body(outer)
    owner = inner if permit else model.graph
    for graph in (model.graph, outer, inner):
        assert ("codes" in graph.initializers) == (graph is owner)
        assert _op_types(graph).count("DequantizeLinear") == int(graph is owner)
    expected = apply(codes, x)
    feeds = {"in_0": x}
    np.testing.assert_allclose(_run(model, feeds)[0], expected, atol=1e-5, rtol=1e-5)
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(tmp_path / "loop")
    options.add_session_config_entry("session.qdq_matmulnbits_accuracy_level", "1")
    session = ort.InferenceSession(
        ir.to_proto(model).SerializeToString(),
        options,
        providers=["CPUExecutionProvider"],
    )
    actual = session.run(None, feeds)[0]
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
    events = json.loads(Path(session.end_profiling()).read_text())
    if tuple(map(int, ort.__version__.split(".")[:2])) >= (1, 28):
        products = [
            event
            for event in events
            if event["cat"] == "Node" and event["args"].get("op_name") == "MatMulNBits"
        ]
        assert len(products) == (6 if permit else 0)


def test_codes_that_a_body_dequantizes_keep_their_shape_there(tmp_path: Path) -> None:
    graph = _Graph()
    sequence = graph.dequantized(
        graph.input("a", _FLOAT, _SEQUENCE_SHAPE), _SCALE, _ZERO_POINT
    )
    codes = np.random.default_rng(7).integers(-64, 65, _OPERAND_SHAPE)
    model = graph.model(
        graph.scan_products(
            sequence,
            graph.constant("codes", codes.astype(np.int8)),
            operand_scale=_KERNEL_SCALES,
        )
    )

    optimize_graph(model)

    # ONNX Runtime needs the shape of a kernel to run its product on integers.
    assert _loop_body(model.graph).inputs[3].shape == ir.Shape(_OPERAND_SHAPE)
    feeds = {"a": _values(5, _SEQUENCE_SHAPE)}
    a = _dequantize(_quantize(feeds["a"], _SCALE, _ZERO_POINT), _SCALE, _ZERO_POINT)
    expected = a @ (codes * _KERNEL_SCALES).astype(np.float32)
    np.testing.assert_array_equal(_run(model, feeds)[0], expected)
    optimized = tmp_path / "optimized.onnx"
    np.testing.assert_allclose(
        _run(model, feeds, optimized_path=optimized)[0], expected, rtol=1e-5
    )
    (fused_loop,) = [n for n in onnx.load(optimized).graph.node if n.op_type == "Loop"]
    (fused_body,) = [a.g for a in fused_loop.attribute if a.name == "body"]
    assert "MatMulIntegerToFloat" in {node.op_type for node in fused_body.node}


def test_a_copy_of_the_weight_in_the_body_reads_the_dequantized_weight() -> None:
    graph = _Graph()
    sequence = graph.dequantized(
        graph.input("a", _FLOAT, _SEQUENCE_SHAPE), _SCALE, _ZERO_POINT
    )
    codes = np.random.default_rng(7).integers(-64, 65, _OPERAND_SHAPE)
    weight = graph.dequantized(
        graph.constant("codes", codes.astype(np.int8)),
        _KERNEL_SCALES,
        np.zeros(4, np.int8),
        axis=1,
    )
    model = graph.model(graph.scan_products(sequence, weight, copied=True))

    optimize_graph(model)

    body = _loop_body(model.graph)
    assert body.inputs[3].dtype == ir.DataType.INT8
    # The node that hands the codes on is their only other reader.
    readers = sorted(node.op_type for node in body.inputs[3].consumers())
    assert readers == ["DequantizeLinear", "Identity"]
    feeds = {"a": _values(5, _SEQUENCE_SHAPE)}
    a = _dequantize(_quantize(feeds["a"], _SCALE, _ZERO_POINT), _SCALE, _ZERO_POINT)
    expected = 2 * (a @ (codes * _KERNEL_SCALES).astype(np.float32))
    np.testing.assert_array_equal(_run(model, feeds)[0], expected)


def test_a_weight_that_the_graph_returns_from_its_loop_stays_a_float() -> None:
    graph = _Graph()
    sequence = graph.input("a", _FLOAT, _SEQUENCE_SHAPE)
    weight = graph.dequantized(
        graph.input("codes", ir.DataType.INT8, _OPERAND_SHAPE), _SCALE, _ZERO_POINT
    )
    products = graph.scan_products(sequence, weight)
    (loop,) = [node for node in graph.builder.nodes if node.op_type == "Loop"]
    model = graph.model(products, loop.outputs[1])

    dequantize_in_loop_bodies(model.graph)

    assert loop.inputs[3] is weight
    assert "DequantizeLinear" not in _op_types(_loop_body(model.graph))


def _activation(graph: _Graph) -> ir.Value:
    x = graph.input("a", _FLOAT, _SEQUENCE_SHAPE)
    return graph.dequantized(x, _SCALE, _ZERO_POINT)


def _changed_by_the_body(graph: _Graph) -> tuple[ir.Value, str]:
    return _activation(graph), "Neg"


def _channel_scale(graph: _Graph) -> tuple[ir.Value, str]:
    x = graph.input("a", _FLOAT, _SEQUENCE_SHAPE)
    scale = np.linspace(0.25, 2.0, _SEQUENCE_SHAPE[-1], dtype=np.float32)
    zero_point = np.zeros(_SEQUENCE_SHAPE[-1], np.int8)
    return graph.dequantized(x, scale, zero_point, axis=2), "Identity"


def _padded_off_the_grid(graph: _Graph) -> tuple[ir.Value, str]:
    return _pad_first_axis(graph, _activation(graph), 0.1), "Identity"


def _rearranged_weight(graph: _Graph) -> tuple[ir.Value, str]:
    codes = graph.input("a", ir.DataType.INT8, _SEQUENCE_SHAPE[::-1])
    weight = graph.dequantized(codes, _SCALE, _ZERO_POINT)
    return graph.layout("Transpose", weight, "a_transposed"), "Identity"


@pytest.mark.parametrize(
    "sequence",
    [
        _changed_by_the_body,
        _channel_scale,
        _padded_off_the_grid,
        _rearranged_weight,
    ],
    ids=[
        "changed by the body",
        "channel scale",
        "padded off the grid",
        "rearranged weight",
    ],
)
def test_leaves_loop_state_that_it_cannot_dequantize_in_the_body(
    sequence: Callable[[_Graph], tuple[ir.Value, str]],
) -> None:
    graph = _Graph()
    state, carried = sequence(graph)
    operand = graph.input("b", _FLOAT, _OPERAND_SHAPE)
    model = graph.model(graph.scan_products(state, operand, carried=carried))

    dequantize_in_loop_bodies(model.graph)

    assert not {"QuantizeLinear", "DequantizeLinear"} & set(
        _op_types(_loop_body(model.graph))
    )


def _weight_product(
    graph: _Graph, op_type: str, weight: ir.Value, *, trans_b: int = 0
) -> tuple[ir.Value, np.ndarray]:
    """Multiply a quantized activation by ``weight``; return the product and the input."""
    assert weight.shape is not None
    rows, columns = weight.shape.numpy()
    contracted, columns = (columns, rows) if trans_b else (rows, columns)
    activation = graph.dequantized(
        graph.input("a", _FLOAT, (5, contracted)), _SCALE, _ZERO_POINT
    )
    attributes = {"transB": ir.AttrInt64("transB", trans_b)} if trans_b else {}
    product = graph.builder.op(
        op_type,
        [activation, weight],
        attributes,
        output=ir.val("product", dtype=_FLOAT, shape=(5, columns)),
    )
    return product, _values(5, (5, contracted))


def _scaled(
    codes: np.ndarray, zero_point: int, scales: np.ndarray, axis: int
) -> np.ndarray:
    offsets = codes.astype(np.int32) - np.int32(zero_point)
    return (offsets * np.expand_dims(scales, 1 - axis)).astype(np.float32)


def _dequantized_operands(graph: ir.Graph) -> list[tuple[str, int]]:
    """Return the products and positions that read DequantizeLinear with several scales."""
    found = []
    for node in graph:
        for index, value in enumerate(node.inputs[:2]):
            producer = None if value is None else value.producer()
            if (
                node.op_type in ("MatMul", "Gemm")
                and producer is not None
                and producer.op_type == "DequantizeLinear"
                and producer.inputs[1] is not None
                and producer.inputs[1].shape != ir.Shape([])
            ):
                found.append((node.outputs[0].name, index))
    return found


@pytest.mark.parametrize(
    ("op_type", "trans_b", "shape"),
    [
        ("MatMul", 0, (4, 4)),
        ("MatMul", 0, (4, 3)),
        ("Gemm", 0, (4, 4)),
        ("Gemm", 1, (4, 4)),
    ],
    ids=["MatMul", "MatMul, not square", "Gemm", "Gemm, transposed"],
)
def test_scale_per_contracted_row_keeps_the_product_in_floating_point(
    op_type: str, trans_b: int, shape: tuple[int, int], tmp_path: Path
) -> None:
    # A Flax kernel quantized with one scale per row has this form.
    axis = 1 if trans_b else 0
    graph = _Graph()
    codes = np.random.default_rng(7).integers(-64, 65, shape).astype(np.int8)
    scales = np.linspace(0.05, 0.4, shape[axis]).astype(np.float32)
    weight = graph.dequantized(
        graph.constant("codes", codes),
        scales,
        np.zeros(shape[axis], np.int8),
        axis=axis,
    )
    product, a = _weight_product(graph, op_type, weight, trans_b=trans_b)
    model = graph.model(product)

    optimize_graph(model)

    assert _dequantized_operands(model.graph) == []
    kernel = _scaled(codes, 0, scales, axis)
    activation = _dequantize(_quantize(a, _SCALE, _ZERO_POINT), _SCALE, _ZERO_POINT)
    expected = activation @ (kernel.T if trans_b else kernel)
    np.testing.assert_allclose(_run(model, {"a": a})[0], expected, rtol=1e-6)
    # ONNX Runtime 1.32 fused the original into QGemm or MatMulIntegerToFloat
    # with the scales taken per column: wrong values, or a failure at run time.
    np.testing.assert_allclose(
        _run(model, {"a": a}, optimized_path=tmp_path / "optimized.onnx")[0],
        expected,
        rtol=1e-6,
    )


def test_scale_per_output_column_still_reaches_an_integer_kernel(
    tmp_path: Path,
) -> None:
    graph = _Graph()
    codes = np.random.default_rng(7).integers(-64, 65, (4, 3)).astype(np.int8)
    scales = np.float32([0.25, 0.5, 1.0])
    weight = graph.dequantized(
        graph.constant("codes", codes), scales, np.zeros(3, np.int8), axis=1
    )
    product, a = _weight_product(graph, "MatMul", weight)
    model = graph.model(product)

    optimize_graph(model)

    assert _dequantized_operands(model.graph) == [("product", 1)]
    optimized = tmp_path / "optimized.onnx"
    activation = _dequantize(_quantize(a, _SCALE, _ZERO_POINT), _SCALE, _ZERO_POINT)
    np.testing.assert_allclose(
        _run(model, {"a": a}, optimized_path=optimized)[0],
        activation @ _scaled(codes, 0, scales, 1),
        rtol=1e-6,
    )
    assert "MatMulIntegerToFloat" in {
        n.op_type for n in onnx.load(optimized).graph.node
    }


def test_block_scales_and_a_left_operand_with_row_scales_stay_in_floating_point(
    tmp_path: Path,
) -> None:
    graph = _Graph()
    codes = np.random.default_rng(7).integers(70, 190, (8, 4)).astype(np.uint8)
    scales = np.linspace(0.05, 0.4, 16).astype(np.float32).reshape(4, 4)
    blocked = dequantize_linear(
        graph.ctx,
        graph.constant("codes", codes),
        graph.constant("codes_scale", scales),
        graph.constant("codes_zero_point", np.full((4, 4), 128, np.uint8)),
        axis=0,
        block_size=2,
        output=ir.val("blocked", dtype=_FLOAT, shape=(8, 4)),
    )
    left = graph.dequantized(
        graph.constant("left", codes.T.copy()),
        scales[0],
        np.full(4, 128, np.uint8),
        axis=0,
    )
    activation = graph.dequantized(
        graph.input("a", _FLOAT, (5, 8)), _SCALE, _ZERO_POINT
    )
    first = graph.builder.op(
        "MatMul",
        [activation, blocked],
        output=ir.val("first", dtype=_FLOAT, shape=(5, 4)),
    )
    second = graph.builder.op(
        "MatMul", [left, blocked], output=ir.val("second", dtype=_FLOAT, shape=(4, 4))
    )
    model = graph.model(first, second)

    optimize_graph(model)

    assert _dequantized_operands(model.graph) == []
    a = _values(5, (5, 8))
    kernel = ((codes.astype(np.int32) - 128) * np.repeat(scales, 2, axis=0)).astype(
        np.float32
    )
    expected = [
        _dequantize(_quantize(a, _SCALE, _ZERO_POINT), _SCALE, _ZERO_POINT) @ kernel,
        _scaled(codes.T, 128, scales[0], 0) @ kernel,
    ]
    for path in (None, tmp_path / "optimized.onnx"):
        for actual, wanted in zip(_run(model, {"a": a}, optimized_path=path), expected):
            np.testing.assert_allclose(actual, wanted, rtol=1e-5, atol=1e-3)
