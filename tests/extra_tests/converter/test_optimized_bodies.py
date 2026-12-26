# tests/extra_tests/converter/test_optimized_bodies.py

"""The graph optimizations also work in the bodies of loops and branches."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from flax import nnx
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax

_X = np.arange(12, dtype=np.float32).reshape(4, 3)


def _body_operators(model: onnx.ModelProto) -> list[list[str]]:
    """The operators in the bodies of the control flow of the main graph."""
    return [
        [node.op_type for node in attribute.g.node]
        for node in model.graph.node
        for attribute in node.attribute
        if attribute.type == onnx.AttributeProto.GRAPH
    ]


def _back(x: jax.Array) -> jax.Array:
    """Return ``x``, after steps that an optimization removes."""
    return x.reshape(12).reshape(4, 3).T.T.astype(np.float32)


@pytest.mark.parametrize(
    "function",
    [
        lambda x: lax.scan(lambda carry, row: (_back(carry), row[None][0]), x, x),
        lambda x: lax.while_loop(
            lambda s: s[0] < 3, lambda s: (s[0] + 1, _back(s[1])), (0, x)
        )[1],
        lambda x: lax.fori_loop(0, 3, lambda i, y: _back(x) + i, x),
        lambda x: lax.cond(x[0, 0] < 1, _back, lambda y: y * 2, x),
        lambda x: lax.cond(
            x[0, 0] < 1, lambda: (_back(x), _back(x)), lambda: (x * 2, x)
        ),
        lambda x: lax.scan(
            lambda c, _: (c, lax.cond(c[0, 0] < 1, _back, jnp.exp, c)), x, length=2
        ),
    ],
    ids=["scan", "while", "fori", "branch", "captured", "branch in a scan"],
)
def test_a_body_can_lead_back_to_a_value_from_outside(
    function: Callable[..., Any],
) -> None:
    assert_matches_jax(function, _X)


def test_layouts_in_the_body_of_a_loop() -> None:
    layers = [nnx.Conv(2, 2, (3, 3), rngs=nnx.Rngs(seed)) for seed in range(3)]

    def step(x: jax.Array, _: None) -> tuple[jax.Array, None]:
        for layer in layers:
            x = nnx.relu(layer(x))
        return x, None

    x = np.random.default_rng(0).normal(size=(1, 5, 5, 2)).astype(np.float32)
    model = assert_matches_jax(lambda x: lax.scan(step, x, length=2)[0], x, rtol=1e-5)
    (body,) = _body_operators(model)
    # The kernels, the input and the result of the body, but nothing in between.
    assert body.count("Transpose") == len(layers) + 2


@pytest.mark.parametrize(
    ("function", "expected"),
    [
        (
            lambda x: lax.scan(
                lambda total, i: (total + x[i], None), x[0], jnp.arange(4)
            )[0],
            {"Clip": 1, "Gather": 2, "Cast": 0, "Squeeze": 0, "Unsqueeze": 0},
        ),
        (
            lambda x: lax.fori_loop(0, 4, lambda i, total: total + x[i], x[0]),
            {"Clip": 1, "Gather": 1, "Cast": 1, "Squeeze": 0, "Unsqueeze": 0},
        ),
    ],
    ids=["scan", "fori"],
)
def test_reading_a_row_in_every_step(
    function: Callable[..., Any], expected: dict[str, int]
) -> None:
    (body,) = _body_operators(assert_matches_jax(function, _X))
    assert {name: body.count(name) for name in expected} == expected
