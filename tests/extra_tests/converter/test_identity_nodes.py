# tests/extra_tests/converter/test_identity_nodes.py

"""An ``Identity`` node stays only where a graph returns a value that is not its own."""

from __future__ import annotations

from collections.abc import Callable

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx import onnx_function
from tests.extra_tests.helpers.runtime import assert_matches_jax, model_nodes


@onnx_function
def _function(x: jax.Array) -> jax.Array:
    return lax.stop_gradient(jnp.tanh(x))


@pytest.mark.parametrize(
    ("fn", "remaining"),
    [
        pytest.param(lambda x: jnp.tanh(lax.stop_gradient(x)), 0, id="before"),
        pytest.param(lambda x: lax.stop_gradient(jnp.tanh(x)), 0, id="after"),
        pytest.param(lambda x: jnp.sort(x), 0, id="sort"),
        pytest.param(
            lambda x: lax.cond(
                x[0] > 0, lambda y: lax.stop_gradient(jnp.tanh(y)), jnp.exp, x
            ),
            0,
            id="branch",
        ),
        pytest.param(lambda x: _function(x), 0, id="function"),
        pytest.param(lambda x: (lax.stop_gradient(x), x + 1), 1, id="input"),
        pytest.param(
            lambda x: lax.cond(x[0] > 0, lambda y: y, jnp.exp, x),
            1,
            id="input of the graph around a branch",
        ),
    ],
)
def test_only_needed_identities_remain(
    fn: Callable[[jax.Array], jax.Array], remaining: int
) -> None:
    model = assert_matches_jax(fn, np.array([0.5, -1.0, 2.0], np.float32))
    operators = [node.op_type for node in model_nodes(model)]
    assert operators.count("Identity") == remaining
