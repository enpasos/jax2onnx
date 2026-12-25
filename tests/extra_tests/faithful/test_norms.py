# tests/extra_tests/faithful/test_norms.py

"""``jnp.linalg.norm`` for all orders, axes and types gives the results of JAX."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax, op_types

_X: np.ndarray = np.random.default_rng(0).normal(size=(2, 4, 5, 3)).astype(np.float32)


@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize(
    ("shape", "ord", "axis", "nodes"),
    [
        ((2, 4, 5, 3), None, None, ["ReduceL2"]),
        ((2, 4, 5, 3), None, (1, 2), ["ReduceL2"]),
        ((2, 4, 5, 3), None, (-1, 0), ["ReduceL2"]),
        ((2, 4, 5, 3), "fro", (2, 1), ["ReduceL2"]),
        ((2, 4, 5, 3), 2, -1, ["ReduceL2"]),
        ((2, 4, 5, 3), 1.0, (1,), ["ReduceL1"]),
        ((4, 5), "fro", None, ["ReduceL2"]),
        ((5,), 2, None, ["ReduceL2"]),
        ((5,), 1, None, ["ReduceL1"]),
        # These norms are something else and keep the operations of JAX.
        ((2, 4, 5, 3), 1, (1, 2), None),
        ((2, 4, 5, 3), np.inf, 1, None),
        ((2, 4, 5, 3), 3, 1, None),
        ((2, 4, 5, 3), 0, 1, None),
        ((4, 5), -1, None, None),
    ],
)
def test_norm(
    shape: tuple[int, ...],
    ord: Any,
    axis: Any,
    nodes: list[str] | None,
    keepdims: bool,
) -> None:
    x = _X.ravel()[: int(np.prod(shape))].reshape(shape)
    model = assert_matches_jax(
        lambda x: jnp.linalg.norm(x, ord=ord, axis=axis, keepdims=keepdims), x
    )
    if nodes is not None:
        assert op_types(model) == set(nodes)


@pytest.mark.parametrize("dtype", ["float16", "float64", "int32"])
def test_norm_of_other_types(dtype: str) -> None:
    with jax.enable_x64(dtype == "float64"):
        x = jnp.asarray(_X * 3, dtype=dtype)
        assert_matches_jax(lambda x: jnp.linalg.norm(x, axis=(1, 2), keepdims=True), x)


def test_norm_with_a_symbolic_batch() -> None:
    model = assert_matches_jax(
        lambda x: x / jnp.linalg.norm(x, axis=-1, keepdims=True),
        _X[:, 0],
        specs=[("B", 5, 3)],
    )
    assert op_types(model) == {"ReduceL2", "Div"}


def test_extreme_values_and_empty_arrays() -> None:
    values = [[np.inf, 1, -np.inf], [np.nan, 1, 2], [1e30, 1e30, 0], [0, 0, 0]]
    x = np.asarray(values, dtype=np.float32)
    assert_matches_jax(lambda x: jnp.linalg.norm(x, axis=1), x)
    assert_matches_jax(lambda x: jnp.linalg.norm(x, axis=0), x[:0])
    assert_matches_jax(lambda x: jnp.linalg.norm(x, axis=1), x[:, :0])


def test_norm_under_transformations() -> None:
    def norm(x: jax.Array) -> jax.Array:
        return jnp.linalg.norm(x, axis=(0, 1), keepdims=True)

    assert_matches_jax(lambda x: jax.vmap(norm)(x), _X)
    assert_matches_jax(lambda x: jax.grad(lambda x: norm(x).sum())(x), _X)

    def constant(x: jax.Array) -> jax.Array:
        with jax.ensure_compile_time_eval():
            scale = jnp.linalg.norm(jnp.asarray(_X[0]), axis=(0, 1))
        return x * scale

    assert_matches_jax(constant, _X)
