# tests/extra_tests/test_vector_products.py

"""A transposed matrix times a vector in optimized ONNX Runtime sessions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort
import pytest

from jax2onnx import to_onnx

_PRODUCTS: dict[str, Callable[[jax.Array, jax.Array], Any]] = {
    "dot": lambda a, v: jnp.dot(a.T, v),
    "dot, vector first": lambda a, v: jnp.dot(v, a.T),
    "matmul": lambda a, v: jnp.matmul(a.T, v),
    "matmul, vector first": lambda a, v: jnp.matmul(v, a.T),
    "matmul, batch": lambda a, v: jnp.matmul(a[None].swapaxes(1, 2), v),
    "matmul, batch last": lambda a, v: jnp.matmul(v, a[None].swapaxes(1, 2)),
    "two vectors": lambda a, v: jnp.dot(a.T[0], v) + jnp.matmul(v, a.T[1]),
    "operator": lambda a, v: a.T @ v,
    "einsum": lambda a, v: jnp.einsum("ij,i->j", a, v),
    "scaled": lambda a, v: jnp.dot(2 * a.T, v) + 1,
    "vmap": lambda a, v: jax.vmap(lambda row: jnp.dot(a.T, row))(a),
    "scan": lambda a, v: jax.lax.scan(
        lambda c, _: (jnp.matmul(jnp.sin(a).T, c), None), v, None, length=2
    )[0],
}


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("name", _PRODUCTS)
def test_transposed_matrix_with_a_vector(name: str, dtype: Any) -> None:
    rng = np.random.default_rng(0)
    # A square matrix hides an ignored transposition from shape checks.
    arrays = [rng.normal(size=shape).astype(dtype) for shape in ((3, 3), (3,))]
    with jax.enable_x64(dtype is np.float64):
        model = to_onnx(_PRODUCTS[name], arrays)
        expected = np.asarray(_PRODUCTS[name](*map(jnp.asarray, arrays)))
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    names = [entry.name for entry in session.get_inputs()]
    (result,) = session.run(None, dict(zip(names, arrays)))
    assert result.dtype == expected.dtype
    np.testing.assert_allclose(
        result, expected, rtol=1e-2 if dtype is np.float16 else 1e-5
    )
