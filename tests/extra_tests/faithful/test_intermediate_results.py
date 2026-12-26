# tests/extra_tests/faithful/test_intermediate_results.py

"""A value inside a function stays the same when it is also a result or captured."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax


def _numbers(*shape: int) -> np.ndarray:
    return np.random.default_rng(0).normal(size=shape).astype(np.float32)


def _turned(x: Any) -> Any:
    return jnp.transpose(x, (1, 0))


def _relu(x: Any) -> Any:
    y = jax.nn.relu(_turned(x))
    return y, _turned(y)


def _two_steps(x: Any) -> Any:
    y = jax.nn.relu(_turned(x))
    return y, _turned(jnp.abs(y))


def _cast(x: Any) -> Any:
    y = (4 * _turned(x)).astype(jnp.int32)
    return y, _turned(y)


def _sum(x: Any) -> Any:
    y = _turned(x) + _turned(jnp.sin(x))
    return y, _turned(y)


def _sum_of_sums(x: Any) -> Any:
    y = _turned(x) + _turned(jnp.sin(x))
    return y, _turned(y + _turned(x))


def _product(x: Any) -> Any:
    y = _turned(x) * _turned(jnp.sin(x))
    return y, _turned(y)


@pytest.mark.parametrize(
    "function", [_relu, _two_steps, _cast, _sum, _sum_of_sums, _product]
)
def test_a_transposed_value_can_be_a_result(function: Callable[..., Any]) -> None:
    assert_matches_jax(function, _numbers(2, 3))


def test_a_branch_can_read_a_transposed_value() -> None:
    def function(x: Any) -> Any:
        y = jax.nn.relu(_turned(x))
        chosen = lax.cond(jnp.sum(x) > 0, lambda: 2 * y, lambda: y + 1)
        return _turned(y), chosen

    assert_matches_jax(function, _numbers(2, 3))


def test_a_branch_can_read_a_reshaped_value() -> None:
    def function(x: Any) -> Any:
        y = jax.nn.relu(jnp.reshape(x, -1))
        chosen = lax.cond(jnp.sum(x) > 0, lambda: 2 * y, lambda: y + 1)
        return jnp.reshape(y, x.shape), chosen

    assert_matches_jax(function, _numbers(2, 3))


@pytest.mark.parametrize("activation", ["relu", "gelu", "sigmoid"])
def test_a_convolutional_network_can_return_its_features(activation: str) -> None:
    rngs = nnx.Rngs(0)
    first = nnx.Conv(3, 4, (3, 3), rngs=rngs)
    norm = nnx.BatchNorm(4, use_running_average=True, rngs=rngs)
    second = nnx.Conv(4, 5, (3, 3), rngs=rngs)

    def function(x: Any) -> Any:
        features = getattr(nnx, activation)(norm(first(x)))
        return features, second(features)

    assert_matches_jax(function, _numbers(2, 8, 6, 3))


def test_a_residual_network_can_return_its_features() -> None:
    rngs = nnx.Rngs(0)
    first = nnx.Conv(3, 3, (3, 3), rngs=rngs)
    second = nnx.Conv(3, 3, (3, 3), rngs=rngs)

    def function(x: Any) -> Any:
        features = first(x) + second(nnx.relu(x))
        return features, second(features)

    assert_matches_jax(function, _numbers(2, 8, 6, 3))
