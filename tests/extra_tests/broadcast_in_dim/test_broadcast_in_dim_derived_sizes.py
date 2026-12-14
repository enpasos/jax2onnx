# tests/extra_tests/broadcast_in_dim/test_broadcast_in_dim_derived_sizes.py

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from jax import lax

from jax2onnx import onnx_function, to_onnx


@onnx_function
def _padded_zeros(x: jax.Array) -> jax.Array:
    return jnp.zeros((x.shape[0] + 2, 3), x.dtype) + x.sum()


def _in_scan_body(x: jax.Array) -> jax.Array:
    def body(carry: jax.Array, step: jax.Array) -> tuple[jax.Array, jax.Array]:
        doubled = jnp.broadcast_to(carry[:1], (2 * x.shape[0], 4))
        return carry + step, doubled + step

    return jax.lax.scan(body, x, jnp.arange(3, dtype=x.dtype))[1]


@pytest.mark.parametrize(
    ("fn", "first_dim"),
    [
        (lambda x: jnp.zeros((2 * x.shape[0], 3), x.dtype) + x.sum(), "2*B"),
        (lambda x: lax.broadcast_in_dim(0.5, (2 * x.shape[0], 3), ()), "2*B"),
        (lambda x: jnp.broadcast_to(x[0], (x.shape[0] + 1, 4)), "B + 1"),
        (
            lambda x: lax.broadcast_in_dim(
                jnp.concatenate([x, x]), (3, 2 * x.shape[0], 4), (1, 2)
            ),
            3,
        ),
        (lambda x: jnp.zeros((x.shape[0] // 2 + 1,), x.dtype) + x.sum(), None),
        (lambda x: _padded_zeros(x) * 2.0, "B + 2"),
        (_in_scan_body, None),
    ],
    ids=[
        "zeros",
        "scalar-constant",
        "row",
        "operand-axis",
        "floor-division",
        "onnx-function",
        "scan-body",
    ],
)
@pytest.mark.parametrize("opset", [13, 21])
def test_broadcast_to_a_size_computed_from_a_symbol(
    fn: Callable[[jax.Array], jax.Array], first_dim: int | str | None, opset: int
) -> None:
    model = to_onnx(fn, [("B", 4)], opset=opset)
    onnx.checker.check_model(model, full_check=True)
    if first_dim is not None:
        declared = model.graph.output[0].type.tensor_type.shape.dim[0]
        assert (declared.dim_param or declared.dim_value) == first_dim

    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (name,) = (arg.name for arg in session.get_inputs())
    for size in (1, 2, 3, 6):
        x = np.linspace(-1.0, 2.0, size * 4, dtype=np.float32).reshape(size, 4)
        (actual,) = session.run(None, {name: x})
        expected = np.asarray(fn(jnp.asarray(x)))
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_two_symbols_in_one_target_size() -> None:
    def fn(x: jax.Array, y: jax.Array) -> jax.Array:
        return jnp.ones((x.shape[0] * y.shape[1], 2), x.dtype) * x.sum() + y.sum()

    model = to_onnx(fn, [("B", 4), (3, "T")], opset=21)
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    names = [arg.name for arg in session.get_inputs()]
    for batch, steps in ((1, 4), (4, 1), (2, 3)):
        x = np.linspace(-1.0, 2.0, batch * 4, dtype=np.float32).reshape(batch, 4)
        y = np.linspace(0.0, 1.0, 3 * steps, dtype=np.float32).reshape(3, steps)
        (actual,) = session.run(None, dict(zip(names, (x, y), strict=True)))
        expected = np.asarray(fn(jnp.asarray(x), jnp.asarray(y)))
        assert actual.shape == expected.shape
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
