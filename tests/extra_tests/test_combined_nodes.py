# tests/extra_tests/test_combined_nodes.py

"""One node in place of several JAX operations gives the same results.

Each case is close to a pattern that a plugin combines, or an input at which the
combined ONNX operator could differ.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax, op_types

_X: np.ndarray = np.asarray([[1, -2, 3], [4, 5, -6], [0.5, -0.25, 8]], dtype=np.float32)


@pytest.mark.parametrize(
    "function",
    [
        lambda x: x / jnp.linalg.norm(x, axis=1, keepdims=True),
        lambda x: x / jnp.linalg.norm(x, axis=1),
        lambda x: x / jnp.linalg.norm(x, axis=0)[:, None],
        lambda x: x / jnp.linalg.norm(x, axis=1).reshape(1, 3),
        lambda x: x / jnp.linalg.norm(x),
        lambda x: x / jnp.linalg.norm(x, axis=1, keepdims=True).astype(jnp.int32),
        lambda x: x / jnp.sum(jnp.abs(x), axis=1),
        lambda x: x / jnp.sum(jnp.abs(x), axis=1, keepdims=True),
    ],
    ids=[
        "rows",
        "norms of rows as a row",
        "norms of columns as a column",
        "reshaped norms",
        "norm of the matrix",
        "rounded norms",
        "sums of rows as a row",
        "sums of rows",
    ],
)
def test_division_by_a_norm(function: Callable[..., Any]) -> None:
    model = assert_matches_jax(function, _X)
    # ONNX Runtime 1.24.1 cannot load LpNormalization of opset 22.
    assert "LpNormalization" not in op_types(model)


def test_a_zero_vector_has_no_direction() -> None:
    matrix = np.asarray([[0, 0], [3, 4]], dtype=np.float32)
    assert_matches_jax(lambda x: x / jnp.linalg.norm(x, axis=1, keepdims=True), matrix)


@pytest.mark.parametrize(
    "function",
    [
        lambda x: (x + 1) / 2,
        lambda x: (x + 1) / 2.00001,
        lambda x: (x + 1) / 1.99999,
        lambda x: jnp.sum(x**2, axis=1),
        lambda x: jnp.sum(x**2.00001, axis=1),
        lambda x: jnp.sum(jnp.abs(x) ** 2.00001, axis=1),
        lambda x: nnx.elu(x, 1.000005),
        lambda x: jax.nn.standardize(x, epsilon=0.0),
        lambda x: jax.nn.standardize(x[:, :1] * jnp.ones(3), epsilon=1e-9),
    ],
    ids=[
        "mean",
        "above 2",
        "below 2",
        "squares",
        "exponent above 2",
        "exponent above 2, positive",
        "elu",
        "standardize",
        "standardize with a small epsilon",
    ],
)
def test_constants_are_compared_exactly(function: Callable[..., Any]) -> None:
    assert_matches_jax(function, _X)


def test_log_sum_exp_overflows_as_in_jax() -> None:
    matrix = np.asarray([[100, 1], [-110, -120], [1, 2]], dtype=np.float32)
    assert_matches_jax(lambda x: jnp.log(jnp.sum(jnp.exp(x), axis=1)), matrix)
    assert_matches_jax(lambda x: jax.lax.log(jnp.sum(jnp.exp(x), axis=1)), matrix)
    assert_matches_jax(lambda x: jax.nn.logsumexp(x, axis=1), matrix)
