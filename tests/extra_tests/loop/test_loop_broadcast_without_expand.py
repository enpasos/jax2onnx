# tests/extra_tests/loop/test_loop_broadcast_without_expand.py

"""Operators in a loop broadcast their operands without a separate Expand."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax, model_nodes


@pytest.mark.parametrize("rows", [1, 3, 4])
@pytest.mark.parametrize("steps", [3, 4])
@pytest.mark.parametrize(
    "operator",
    [
        lambda a, b: a + b,
        lambda a, b: a - b,
        lambda a, b: a * b,
        lambda a, b: a / (1 + b * b),
    ],
    ids=["add", "sub", "mul", "div"],
)
def test_one_row_meets_a_matrix(
    operator: Callable[[jax.Array, jax.Array], jax.Array], steps: int, rows: int
) -> None:
    def step(carry: jax.Array, x: jax.Array) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        row = jnp.broadcast_to(x, (1, 5))
        total = jnp.sum(carry, axis=0, keepdims=True)
        results = operator(total, carry), operator(carry, total), operator(row, total)
        return operator(carry, row), results

    rng = np.random.default_rng(0)
    carry = rng.normal(size=(rows, 5)).astype(np.float32)
    xs = rng.normal(size=(steps, 5)).astype(np.float32)
    model = assert_matches_jax(
        lambda carry, xs: jax.lax.scan(step, carry, xs), carry, xs, rtol=1e-5, atol=1e-5
    )
    assert "Expand" not in {node.op_type for node in model_nodes(model)}
