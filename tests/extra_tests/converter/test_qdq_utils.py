# tests/extra_tests/converter/test_qdq_utils.py

from __future__ import annotations

from typing import Any, Final

import ml_dtypes
import numpy as np
import onnx
import onnx_ir as ir
import pytest

from jax2onnx.converter.ir_context import IRContext
from jax2onnx.plugins._qdq_utils import (
    dequantize_linear,
    quantize_linear,
    zero_point_like,
)

ort: Any = pytest.importorskip("onnxruntime")

_FLOAT: Final[ir.DataType] = ir.DataType.FLOAT


def _qdq_graph(
    scale: Any,
    zero_point: Any,
    *,
    opset: int,
    axis: int | None = None,
    block_size: int | None = None,
    x_dtype: ir.DataType = _FLOAT,
    out_dtype: ir.DataType = _FLOAT,
    shape: tuple[int, ...] = (2, 4),
) -> ir.Model:
    """Build ``x -> QuantizeLinear -> DequantizeLinear -> y``."""
    ctx = IRContext(opset=opset)
    x = ir.val("x", dtype=x_dtype, shape=shape)
    ctx.builder.inputs.append(x)
    scale_value = ctx.builder.add_initializer_from_array("scale", np.asarray(scale))
    zero_point_value = ctx.builder.add_initializer_from_array(
        "offset", np.asarray(zero_point)
    )
    codes = quantize_linear(
        ctx, x, scale_value, zero_point_value, axis=axis, block_size=block_size
    )
    output = ir.val("y", dtype=out_dtype, shape=shape)
    result = dequantize_linear(
        ctx,
        codes,
        scale_value,
        zero_point_value,
        axis=axis,
        block_size=block_size,
        output=output,
    )
    assert result is output
    ctx.builder.outputs.append(result)
    return ctx.builder.to_ir_model(name="qdq", ir_version=10)


def _run(model: ir.Model, x: np.ndarray) -> np.ndarray:
    proto = ir.to_proto(model)
    onnx.checker.check_model(proto, full_check=True)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        proto.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    result: np.ndarray = session.run(None, {"x": x})[0]
    return result


def _node(model: ir.Model, op_type: str) -> ir.Node:
    (node,) = [node for node in model.graph if node.op_type == op_type]
    return node


@pytest.mark.parametrize(
    ("code_dtype", "opset", "low", "high"),
    [
        (np.int8, 10, -128, 127),
        (np.uint8, 10, 0, 255),
        (np.int16, 21, -32768, 32767),
        (np.uint16, 21, 0, 65535),
        (ml_dtypes.int4, 21, -8, 7),
        (ml_dtypes.uint4, 21, 0, 15),
        (ml_dtypes.int2, 25, -2, 1),
        (ml_dtypes.uint2, 25, 0, 3),
    ],
)
def test_integer_codes_round_half_to_even_and_saturate_from_their_first_opset(
    code_dtype: Any, opset: int, low: int, high: int
) -> None:
    scale, zero_point = np.float32(0.5), 1
    x = np.array([[0.25, 0.75, -0.25, 0.0], [-1e5, 1e5, 0.5, -0.5]], np.float32)

    result = _run(_qdq_graph(scale, code_dtype(zero_point), opset=opset), x)

    codes = np.clip(np.round(x / scale) + zero_point, low, high)
    np.testing.assert_array_equal(result, (codes - zero_point) * scale)


@pytest.mark.parametrize("code_dtype", [ml_dtypes.float8_e4m3fn, ml_dtypes.float8_e5m2])
def test_float8_codes_saturate_to_the_largest_finite_value(code_dtype: Any) -> None:
    x = np.array([[0.3, -1.2, 5.0, 0.0], [1e6, -1e6, 33.0, 0.1]], np.float32)

    result = _run(_qdq_graph(np.float32(1), code_dtype(0), opset=19), x)

    largest = float(ml_dtypes.finfo(code_dtype).max)
    np.testing.assert_array_equal(
        result, np.clip(x, -largest, largest).astype(code_dtype).astype(np.float32)
    )


def test_channel_and_block_scales_apply_along_the_axis() -> None:
    x = np.arange(8, dtype=np.float32).reshape(2, 4)
    channel_scale = np.array([0.5, 1, 2, 4], np.float32)
    block_scale = np.array([[0.5, 1], [2, 4]], np.float32)

    channel = _qdq_graph(channel_scale, np.zeros(4, np.int8), opset=13, axis=1)
    block = _qdq_graph(
        block_scale, np.zeros((2, 2), np.int8), opset=21, axis=1, block_size=2
    )

    np.testing.assert_array_equal(
        _run(channel, x), np.round(x / channel_scale) * channel_scale
    )
    repeated = np.repeat(block_scale, 2, axis=1)
    np.testing.assert_array_equal(_run(block, x), np.round(x / repeated) * repeated)
    for op_type in ("QuantizeLinear", "DequantizeLinear"):
        assert set(_node(channel, op_type).attributes) == {"axis"}
        assert set(_node(block, op_type).attributes) == {"axis", "block_size"}


@pytest.mark.parametrize(
    ("scale", "zero_point", "options", "opset", "message"),
    [
        (np.float32(1), ml_dtypes.int4(0), {}, 20, "INT4 codes requires opset 21"),
        (np.float32(1), ml_dtypes.int2(0), {}, 24, "INT2 codes requires opset 25"),
        (
            np.float32(1),
            ml_dtypes.float8_e4m3fn(0),
            {},
            18,
            "FLOAT8E4M3FN codes requires opset 19",
        ),
        (np.float16(1), np.int8(0), {}, 18, "FLOAT16 scale requires opset 19"),
        (
            ml_dtypes.float8_e8m0fnu(1),
            np.int8(0),
            {},
            23,
            "FLOAT8E8M0 scale requires opset 24",
        ),
        (
            np.ones(4, np.float32),
            np.zeros(4, np.int8),
            {"axis": 1},
            12,
            "scale per channel requires opset 13",
        ),
        (
            np.ones((2, 2), np.float32),
            np.zeros((2, 2), np.int8),
            {"axis": 1, "block_size": 2},
            20,
            "scale per block requires opset 21",
        ),
    ],
)
def test_names_the_feature_and_opset_a_node_needs(
    scale: Any, zero_point: Any, options: dict[str, int], opset: int, message: str
) -> None:
    with pytest.raises(NotImplementedError, match=message):
        _qdq_graph(scale, zero_point, opset=opset, **options)


@pytest.mark.parametrize(
    ("scale", "zero_point", "message"),
    [
        (np.float32(1), np.int64(0), "INT64 codes"),
        (np.float64(1), np.int8(0), "DOUBLE scale"),
    ],
)
def test_rejects_dtypes_outside_the_operator_schemas(
    scale: Any, zero_point: Any, message: str
) -> None:
    with pytest.raises(TypeError, match=message):
        _qdq_graph(scale, zero_point, opset=23)


def test_half_precision_values_are_quantized_and_dequantized_in_float32() -> None:
    # 0.1 is inexact in both formats, so float16 arithmetic would differ.
    x = np.array([[12.7, -12.8, 0.3, 1.0], [7.7, 5.5, -3.3, 2.2]], np.float16)
    scale = np.float32(0.1)
    model = _qdq_graph(
        scale,
        np.int8(0),
        opset=23,
        x_dtype=ir.DataType.FLOAT16,
        out_dtype=ir.DataType.FLOAT16,
    )

    assert [node.op_type for node in model.graph] == [
        "Cast",
        "QuantizeLinear",
        "DequantizeLinear",
        "Cast",
    ]
    codes = np.clip(np.round(x.astype(np.float32) / scale), -128, 127)
    np.testing.assert_array_equal(
        _run(model, x), (codes.astype(np.float32) * scale).astype(np.float16)
    )


def test_power_of_two_scale_computes_in_float32() -> None:
    # ONNX Runtime has no kernel for FLOAT8E8M0 scales; check the schema only.
    model = _qdq_graph(ml_dtypes.float8_e8m0fnu(0.5), np.int8(0), opset=24)

    onnx.checker.check_model(ir.to_proto(model), full_check=True)
    quantize, dequantize = model.graph
    assert quantize.attributes["precision"].value == _FLOAT
    assert dequantize.attributes["output_dtype"].value == _FLOAT


@pytest.mark.parametrize("in_function", [False, True])
def test_zero_point_has_the_shape_of_the_scale_in_every_scope(
    in_function: bool,
) -> None:
    ctx = IRContext(opset=21)
    if in_function:
        ctx = ctx.create_child_context(scope="function")
    scale = ir.val("scale", dtype=_FLOAT, shape=[2, 3])

    zero_point = zero_point_like(ctx, scale, ir.DataType.INT4)

    assert zero_point.dtype == ir.DataType.INT4
    assert zero_point.const_value is not None
    np.testing.assert_array_equal(
        zero_point.const_value.numpy(), np.zeros((2, 3), ml_dtypes.int4)
    )
    # An ONNX Function body cannot own initializers.
    producer = zero_point.producer()
    if in_function:
        assert producer is not None and producer.op_type == "Constant"
    else:
        assert producer is None and zero_point.is_initializer()
