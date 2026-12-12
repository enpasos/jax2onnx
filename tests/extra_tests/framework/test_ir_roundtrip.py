# tests/extra_tests/framework/test_ir_roundtrip.py

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnx_ir as ir
import onnxruntime as ort
import pytest

from jax2onnx.user_interface import to_onnx


def _smoke_function(x: jax.Array) -> jax.Array:
    return jnp.cos(x) + jnp.sin(x)


def test_ir_model_serializes_to_proto() -> None:
    model_ir = to_onnx(
        _smoke_function,
        [(4,)],
        return_mode="ir",
        opset=18,
        model_name="ir_roundtrip_smoke",
    )

    model_proto = ir.to_proto(model_ir)
    onnx.checker.check_model(model_proto)

    assert model_proto.graph.name == "ir_roundtrip_smoke"
    assert any(node.op_type == "Add" for node in model_proto.graph.node)


def test_ir_optimization_preserves_signed_zero_attributes() -> None:
    def activations(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.nn.elu(x, alpha=0.0), jax.nn.elu(x, alpha=-0.0)

    model = ir.to_proto(to_onnx(activations, [(3,)], return_mode="ir"))
    onnx.checker.check_model(model, full_check=True)
    alphas = [
        attr.f
        for node in model.graph.node
        if node.op_type == "Elu"
        for attr in node.attribute
        if attr.name == "alpha"
    ]
    assert sorted(np.signbit(alphas).tolist()) == [False, True]
    assert alphas == [0.0, 0.0]


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("integer_input", [False, True])
@pytest.mark.parametrize("reciprocals", [False, True])
def test_leaky_relu_signed_zero_in_onnx_runtime(
    x64: bool, integer_input: bool, reciprocals: bool
) -> None:
    # Keep the activations internal in the reciprocal case. Public outputs
    # can prevent ONNX Runtime from merging the two nodes.
    def slopes(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        a = jax.nn.leaky_relu(x, negative_slope=0.0)
        b = jax.nn.leaky_relu(x, negative_slope=-0.0)
        return (1 / a, 1 / b) if reciprocals else (a, b)

    float_dtype = np.float64 if x64 else np.float32
    x = np.array(
        [-3.0, -1.0, -0.0, 0.0, 1.0], dtype=np.int32 if integer_input else float_dtype
    )
    with jax.enable_x64(x64):
        expected_outputs = slopes(jnp.asarray(x))
        model = to_onnx(slopes, [x])
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    outputs = session.run(None, {model.graph.input[0].name: x})
    for actual, expected in zip(outputs, expected_outputs, strict=True):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
