# tests/extra_tests/converter/test_merged_layout_changes.py

"""One ``Reshape`` does what several layout changes in a row do."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from flax import nnx
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx import onnx_function
from tests.extra_tests.helpers.runtime import assert_matches_jax, model_nodes

_IMAGE = np.arange(24, dtype=np.float32).reshape(2, 3, 4)


def _layout_changes(function: Callable[..., Any], *inputs: Any, **options: Any) -> int:
    model = assert_matches_jax(function, *inputs, **options)
    operators = [node.op_type for node in model_nodes(model)]
    return sum(map(operators.count, ("Reshape", "Squeeze", "Unsqueeze")))


@pytest.mark.parametrize("batch", [2, "B"])
@pytest.mark.parametrize(
    "function",
    [
        lambda x: x.reshape(-1).reshape(6, -1),
        lambda x: x.reshape(x.shape[0], 12).reshape(x.shape[0], 2, 6),
        lambda x: x[:, None].reshape(x.shape[0], 6, 2),
        lambda x: x.reshape(x.shape[0], 1, 12).squeeze(1),
        lambda x: x[None][..., None],
        lambda x: x[:, None].reshape(-1, 1)[None],
        lambda x: x.reshape(-1, 4).reshape(-1)[:, None].reshape(-1, 2),
    ],
)
def test_layout_changes_in_a_row_are_one_operator(
    function: Callable[[jax.Array], jax.Array], batch: int | str
) -> None:
    assert _layout_changes(function, _IMAGE, specs=[(batch, 3, 4)]) == 1


@pytest.mark.parametrize("batch", [2, "B"])
def test_layers_take_the_array_before_a_layout_change(batch: int | str) -> None:
    layer = nnx.Linear(6, 5, rngs=nnx.Rngs(0))
    # The layer joins the leading axes, multiplies, and splits them again.
    count = _layout_changes(
        lambda x: layer(x.reshape(-1, 2, 6)), _IMAGE, specs=[(batch, 3, 4)]
    )
    assert count == 2


@pytest.mark.parametrize("batch", [2, "B"])
def test_the_last_operator_stays_if_the_others_have_no_effect(batch: int | str) -> None:
    model = assert_matches_jax(
        lambda x: jnp.squeeze(x.reshape(-1, 12).reshape(x.shape)[:, None], 1).T * 2,
        _IMAGE,
        specs=[(batch, 3, 4)],
    )
    assert [node.op_type for node in model.graph.node] == ["Transpose", "Mul"]
    model = assert_matches_jax(
        lambda x: jnp.squeeze(x.reshape(-1, 6).reshape(x.shape), 1),
        _IMAGE.reshape(2, 1, 12),
        specs=[(batch, 1, 12)],
    )
    assert [node.op_type for node in model.graph.node] == ["Squeeze"]


def test_layout_changes_to_a_scalar_are_one_operator() -> None:
    number = np.ones(1, np.float32)
    assert _layout_changes(lambda x: x.reshape(1, 1).reshape(()), number) == 1


def test_layout_changes_of_values_that_are_read_twice_stay() -> None:
    def function(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        rows = x.reshape(6, 4)
        columns = rows.reshape(4, 6)
        return rows, columns, columns.reshape(-1)

    assert _layout_changes(function, _IMAGE) == 3


@onnx_function
def _flatten_twice(x: jax.Array) -> jax.Array:
    return jnp.tanh(x.reshape(6, 4).reshape(3, 8))


def test_layout_changes_in_bodies_and_functions() -> None:
    def loop(x: jax.Array) -> jax.Array:
        def body(total: jax.Array, row: jax.Array) -> tuple[jax.Array, jax.Array]:
            pairs = (row + total.sum()).reshape(-1).reshape(2, 6)
            return total + 1, pairs[None].reshape(6, 2)

        return lax.scan(body, jnp.zeros(3), x)[1]

    assert _layout_changes(lambda x: _flatten_twice(x) + 1, _IMAGE) == 1
    assert _layout_changes(loop, _IMAGE) == 1


@pytest.mark.parametrize(
    ("function", "operators"),
    [
        (lambda x, i: jax.vmap(lambda i: x[i])(i), ["Clip", "Gather"]),
        (
            lambda x, i: jax.vmap(lambda rows, i: rows[i - 1])(x, i),
            ["Sub", "Clip", "Unsqueeze", "Cast", "GatherND"],
        ),
        (
            lambda x, i: jax.vmap(lambda i: jax.vmap(lambda i: x[i])(i[None]))(i),
            ["Reshape", "Clip", "Gather"],
        ),
    ],
)
def test_reads_add_no_axis_that_is_removed_again(
    function: Callable[..., Any], operators: list[str]
) -> None:
    model = assert_matches_jax(function, _IMAGE, np.array([1, -5], np.int32))
    assert [node.op_type for node in model.graph.node] == operators


def test_axes_that_a_read_adds_stay_if_they_are_used() -> None:
    def function(x: jax.Array, i: jax.Array) -> tuple[jax.Array, jax.Array]:
        found = x[i[:, None]]
        return found, found.squeeze(1) * 2

    model = assert_matches_jax(function, _IMAGE, np.array([1, 0, 1], np.int32))
    assert "Squeeze" in [node.op_type for node in model.graph.node]
    # The removed axis belongs to the array, not to the positions.
    assert_matches_jax(
        lambda x, i: x[:, :1][i[:, None]].squeeze(2), _IMAGE, np.array([1, 0], np.int32)
    )
