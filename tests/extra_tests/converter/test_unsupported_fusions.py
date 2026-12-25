# tests/extra_tests/converter/test_unsupported_fusions.py

"""Patterns that ONNX Runtime fuses wrongly are exported in another form."""

from __future__ import annotations

from collections.abc import Callable
from itertools import product
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnx_ir as ir
import onnxruntime as ort
import pytest

from jax2onnx import onnx_function, to_onnx
from jax2onnx.converter.unsupported_fusions import avoid_unsupported_fusions
from tests.extra_tests.helpers.runtime import assert_matches_jax, model_nodes


def _model(
    *, left: bool, scales: str, quantized_vector: bool, bias: bool
) -> onnx.ModelProto:
    """``vector @ matrix``, or ``matrix @ vector`` without ``left``."""
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 120, (6, 6)).astype(np.uint8)
    axis = {"tensor": None, "column": 1, "row": 0}[scales]
    shape = () if axis is None else (6,)
    constants: dict[str, Any] = {
        "codes": codes,
        "scale": np.asarray(rng.random(shape) * 0.1 + 0.01, np.float32),
        "zero": np.zeros(shape, np.uint8),
        "vector_scale": np.float32(0.05),
        "vector_zero": np.int8(3),
        "bias": rng.normal(size=6).astype(np.float32),
    }
    options = {} if axis is None else {"axis": axis}
    nodes = [
        helper.make_node(
            "DequantizeLinear", ["codes", "scale", "zero"], ["matrix"], **options
        )
    ]
    vector = "x"
    if quantized_vector:
        pair = ["vector_scale", "vector_zero"]
        nodes.append(helper.make_node("QuantizeLinear", ["x", *pair], ["x_codes"]))
        nodes.append(helper.make_node("DequantizeLinear", ["x_codes", *pair], ["x_f"]))
        vector = "x_f"
    operands = [vector, "matrix"] if left else ["matrix", vector]
    nodes.append(helper.make_node("MatMul", operands, ["product"]))
    last = ["product", "bias"] if bias else ["product"]
    nodes.append(helper.make_node("Add" if bias else "Neg", last, ["y"]))
    read = {name for node in nodes for name in node.input}
    graph = helper.make_graph(
        nodes,
        "vector_product",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [6])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [6])],
        [
            numpy_helper.from_array(np.asarray(value), name)
            for name, value in constants.items()
            if name in read
        ],
        value_info=[helper.make_tensor_value_info(vector, TensorProto.FLOAT, [6])]
        * quantized_vector
        + [helper.make_tensor_value_info("matrix", TensorProto.FLOAT, [6, 6])],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10
    )


def _run(model: onnx.ModelProto, x: Any, *, optimize: bool) -> Any:
    options = ort.SessionOptions()
    levels = ort.GraphOptimizationLevel
    options.graph_optimization_level = (
        levels.ORT_ENABLE_ALL if optimize else levels.ORT_DISABLE_ALL
    )
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    return session.run(None, {"x": x})[0]


@pytest.mark.parametrize(
    ("left", "scales", "quantized_vector", "bias"),
    list(
        product(
            (True, False), ("tensor", "column", "row"), (True, False), (True, False)
        )
    ),
)
def test_dequantized_matrix_with_a_vector(
    left: bool, scales: str, quantized_vector: bool, bias: bool
) -> None:
    original = _model(
        left=left, scales=scales, quantized_vector=quantized_vector, bias=bias
    )
    onnx.checker.check_model(original, full_check=True)
    typed = ir.serde.deserialize_model(original)
    avoid_unsupported_fusions(typed)
    rewritten = ir.serde.serialize_model(typed)
    onnx.checker.check_model(rewritten, full_check=True)
    operators = {node.op_type for node in rewritten.graph.node}
    assert "Einsum" in operators and "MatMul" not in operators

    x = np.random.default_rng(2).normal(size=6).astype(np.float32) * 2
    np.testing.assert_allclose(
        _run(rewritten, x, optimize=True),
        _run(original, x, optimize=False),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "function",
    [
        lambda a, v: a.T @ v,
        lambda a, v: v @ a.T,
        lambda a, v: jnp.einsum("ij,i->j", a, v),
        lambda a, v: jnp.dot(jnp.swapaxes(a, 0, 1) * 2, v) + 1,
        lambda a, v: jax.vmap(lambda row: a.T @ row)(a),
        lambda a, v: jax.lax.scan(lambda c, _: (jnp.sin(a).T @ c, None), v, None, 2)[0],
    ],
    ids=["left", "right", "einsum", "scaled", "vmap", "scan"],
)
def test_transposed_matrix_with_a_vector(function: Any, dtype: Any) -> None:
    rng = np.random.default_rng(0)
    # A square matrix hides an ignored transposition from shape checks.
    matrix, vector = rng.normal(size=(3, 3)), rng.normal(size=3)
    arguments = [matrix.astype(dtype), vector.astype(dtype)]
    with jax.enable_x64(dtype is np.float64):
        model = to_onnx(function, arguments)
        expected = np.asarray(function(*map(jnp.asarray, arguments)))
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    names = [entry.name for entry in session.get_inputs()]
    (result,) = session.run(None, dict(zip(names, arguments)))
    np.testing.assert_allclose(result, expected, rtol=1e-5)


@pytest.mark.parametrize(
    "function",
    [
        lambda x: x.T @ x,
        lambda x: x @ jnp.tanh(x.T),
        jax.nn.silu,
        lambda x: x * jax.nn.sigmoid(2 * x),
    ],
    ids=["transposed", "transposed-tanh", "silu", "scaled-silu"],
)
def test_float64_patterns(function: Callable[[jax.Array], jax.Array]) -> None:
    with jax.enable_x64(True):
        x = np.random.default_rng(0).normal(size=(3, 4))
        model = to_onnx(function, [x])
        onnx.checker.check_model(model, full_check=True)
        session = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]
        )
        (result,) = session.run(None, {session.get_inputs()[0].name: x})
        np.testing.assert_allclose(result, function(jnp.asarray(x)), rtol=1e-14)


@onnx_function
def _quotient(number: jax.Array, y: jax.Array) -> jax.Array:
    return number // y


# ONNX Runtime also finds the number one behind these calculations.
_QUOTIENTS: dict[str, Callable[[jax.Array, jax.Array], jax.Array]] = {
    "division": lambda y, z: (1 // y) * z,
    "remainder": lambda y, z: 1 % y,
    "fmod": lambda y, z: jnp.fmod(1, y),
    "divmod": lambda y, z: jnp.divmod(1, y)[1],
    "one element": lambda y, z: (jnp.array([1]) // y) * z,
    "calculated": lambda y, z: (jnp.max(jnp.array([1, 0])) // y) * z,
    "argument of a function": lambda y, z: _quotient(jnp.asarray(1), y) * z,
    "loop": lambda y, z: jax.lax.scan(
        lambda total, _: (total + (1 // y) * z, None), z, None, length=2
    )[0],
}


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("name", list(_QUOTIENTS))
def test_products_with_the_quotient_of_one(name: str, dtype: Any) -> None:
    y, z = np.array([1, 2, -1, 4, -7], dtype), np.array([9, 8, 7, 6, 5], dtype)
    with jax.enable_x64(dtype is np.int64):
        assert_matches_jax(_QUOTIENTS[name], y, z)


def test_other_quotients_stay_a_division() -> None:
    model = to_onnx(lambda y: (np.int32(3) // y) * y, [np.array([1, 2], np.int32)])
    assert "Neg" not in {node.op_type for node in model.graph.node}


_MATRIX = np.random.default_rng(0).normal(size=(4, 4)).astype(np.float16)


@onnx_function
def _project(x: jax.Array) -> jax.Array:
    return x @ jnp.asarray(_MATRIX)


@pytest.mark.parametrize(
    "function",
    [
        lambda x: jnp.swapaxes(x, 0, 1) @ jnp.asarray(_MATRIX),
        lambda x: jnp.asarray(_MATRIX) @ x.transpose(1, 2, 0),
        lambda x: jnp.tanh(x.transpose(1, 0, 2)) @ jnp.asarray(_MATRIX),
        lambda x: _project(jnp.swapaxes(x, 0, 1)),
    ],
    ids=["left", "right", "tanh", "function"],
)
def test_float16_product_after_moving_the_first_axis(
    function: Callable[[jax.Array], jax.Array],
) -> None:
    x = np.random.default_rng(1).normal(size=(4, 3, 4)).astype(np.float16)
    model = to_onnx(function, [x])
    # ONNX Runtime ends the process otherwise, so look at the model first.
    assert "MatMul" not in {node.op_type for node in model_nodes(model)}
    assert_matches_jax(function, x, rtol=5e-3, atol=5e-3)


_AVERAGE = jax.vmap(eqx.nn.AvgPool2d(2))


@onnx_function
def _average(x: jax.Array) -> jax.Array:
    y: jax.Array = _AVERAGE(x)
    return y


@pytest.mark.parametrize("opset", [17, 18, 20, 21, 23])
@pytest.mark.parametrize("amounts", [(0, 1), (2, 2)], ids=["end", "large"])
@pytest.mark.parametrize("pool", [_AVERAGE, _average], ids=["graph", "function"])
def test_padding_in_front_of_an_average_pool(
    pool: Callable[[jax.Array], jax.Array], amounts: tuple[int, int], opset: int
) -> None:
    """ONNX Runtime joins them, and older versions calculate or load the result wrongly."""

    def fn(x: jax.Array) -> jax.Array:
        return pool(jnp.pad(x, ((0, 0), (0, 0), amounts, amounts)))

    x = np.random.default_rng(0).normal(size=(2, 3, 5, 4)).astype(np.float32)
    model = assert_matches_jax(fn, x, opset=opset)
    (node,) = [n for n in model_nodes(model) if n.op_type == "AveragePool"]
    names = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    # Every version that joins the others calculates correctly.
    kept_apart = opset < 21 or max(amounts) == 2
    assert names.get("auto_pad") == (b"VALID" if kept_apart else None)
    assert "pads" not in names
