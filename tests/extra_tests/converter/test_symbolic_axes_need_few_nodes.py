# tests/extra_tests/converter/test_symbolic_axes_need_few_nodes.py

"""Reads, updates and reshapes of an axis with a symbolic size.

ONNX has short forms for them. The model calculates a size only if it needs one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest

from jax2onnx import to_onnx
from tests.extra_tests.helpers.runtime import run_onnx

_CASES: dict[str, tuple[Callable[[jax.Array], Any], list[str]]] = {
    "first": (lambda x: x[0], ["Gather"]),
    "last": (lambda x: x[-1], ["Gather"]),
    "last_in_batch": (lambda x: x.T[:, -1], ["Transpose", "Gather"]),
    "second": (lambda x: x[1], ["Slice", "Gather"]),
    "second_from_the_end": (lambda x: x[-2], ["Slice", "Gather"]),
    "first_and_last": (lambda x: x[jnp.asarray([0, -1])], ["Gather"]),
    "row_and_column": (lambda x: x[-1, 2], ["Slice", "Squeeze"]),
    "every_second": (lambda x: x[::2], ["Slice"]),
    "every_second_but_the_last": (lambda x: x[1:-1:2], ["Slice"]),
    "backwards": (lambda x: x[::-1], ["Slice"]),
    "steps_on_both_axes": (lambda x: x[::3, 1::2], ["Slice"]),
    "steps_and_a_window": (lambda x: x[::2, 1:], ["Slice"]),
    "steps_in_a_column": (lambda x: x[::2, 1], ["Slice", "Squeeze"]),
    "from_the_second": (lambda x: x[1:], ["Slice"]),
    "without_the_last": (lambda x: x[:-1], ["Slice"]),
    "at_most_three": (lambda x: x[:3], ["Slice"]),
    "the_last_three": (lambda x: x[-3:], ["Slice"]),
    "without_both_ends": (lambda x: x[1:-1], ["Slice"]),
    "between_two_numbers": (lambda x: x[2:-3], ["Slice"]),
    "between": (lambda x: x[-3:-1], ["Slice"]),
    "other_axis": (lambda x: x[:, 1:3], ["Slice"]),
    "everything": (lambda x: lax.slice(x, (0, 0), x.shape) + 1, ["Add"]),
    "dynamic_slice": (
        lambda x: lax.dynamic_slice(x, (x.shape[0] - 1, 1), (1, 2)),
        ["Slice"],
    ),
    "write_first": (lambda x: x.at[0].set(0.0), ["Slice", "Concat"]),
    "write_last": (lambda x: x.at[-1].set(0.0), ["Slice", "Concat"]),
    "split_an_axis": (lambda x: x.reshape(x.shape[0], 2, 2), ["Reshape"]),
    "join_all_axes": (lambda x: x.reshape(-1), ["Reshape"]),
    "add_axes": (lambda x: x[:, None, :, None], ["Reshape"]),
    "repeat_new_axis": (
        lambda x: jnp.broadcast_to(x[:, None], (x.shape[0], 3, 4)),
        ["Reshape", "Expand"],
    ),
}


def _operators(model: onnx.ModelProto) -> list[str]:
    return [node.op_type for node in model.graph.node]


@pytest.mark.parametrize("name", list(_CASES))
def test_symbolic_axis(name: str) -> None:
    function, operators = _CASES[name]
    model = to_onnx(function, [("B", 4)])
    onnx.checker.check_model(model, full_check=True)
    found = _operators(model)
    if name.startswith("write"):  # The layout of the new values can differ.
        found = [operator for operator in found if operator not in {"Reshape"}]
    assert found == operators
    for size in (1, 2, 3, 5):
        x = np.arange(4 * size, dtype=np.float32).reshape(size, 4)
        for optimize in (True, False):
            (actual,) = run_onnx(model, [x], optimize=optimize)
            np.testing.assert_array_equal(actual, function(jnp.asarray(x)))


@pytest.mark.parametrize(
    ("function", "operators"),
    [
        (lambda x: x[:, None], ["Unsqueeze"]),
        (lambda x: x[:, None, :, None] + 1, ["Unsqueeze", "Add"]),
        (lambda x: jnp.squeeze(x[:, None] + 1, 1), ["Unsqueeze", "Add", "Squeeze"]),
        (lambda x: x[:, 0], ["Gather"]),
        (lambda x: x[:, 2], ["Slice", "Gather"]),
        (lambda x: x[1:, ::2], ["Slice"]),
        (lambda x: x[jnp.asarray([0, 0, -1]), 1:], ["Slice", "Gather"]),
        (lambda x: x[::2, None, :-1], ["Slice", "Unsqueeze"]),
    ],
)
def test_two_symbolic_axes(function: Callable[..., Any], operators: list[str]) -> None:
    model = to_onnx(function, [("B", "T")])
    onnx.checker.check_model(model, full_check=True)
    assert _operators(model) == operators
    for size in ((1, 1), (1, 4), (3, 1), (5, 2), (4, 3)):
        x = np.random.default_rng(0).normal(size=size).astype(np.float32)
        (actual,) = run_onnx(model, [x])
        np.testing.assert_array_equal(actual, function(jnp.asarray(x)))


def _read_at(x: jax.Array, positions: jax.Array) -> jax.Array:
    """The nearest elements, with a primitive that accepts positions of any type."""
    numbers = lax.GatherDimensionNumbers((), (0,), (0,))
    return lax.gather(x, positions[:, None], numbers, (1,), mode="clip")


@pytest.mark.parametrize("step", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("divisor", [1, 2, 4])
def test_steps_with_any_number_of_positions(step: int, divisor: int) -> None:
    def function(x: jax.Array) -> jax.Array:
        return _read_at(x, lax.iota(np.int32, x.shape[0] // divisor) * step)

    model = to_onnx(function, [("T",)])
    for size in (1, 4, 5, 9, 12):
        x = np.arange(size, dtype=np.float32)
        (actual,) = run_onnx(model, [x])
        np.testing.assert_array_equal(actual, function(jnp.asarray(x)))


@pytest.mark.parametrize(
    "function",
    [
        lambda x: _read_at(x, lax.iota(np.int8, x.shape[0])),
        lambda x: _read_at(x, jnp.asarray(x.shape[0]).astype(np.int8)[None] - 1),
    ],
)
def test_positions_overflow_as_in_jax(
    function: Callable[[jax.Array], jax.Array],
) -> None:
    model = to_onnx(function, [("T",)])
    for size in (5, 200):
        x = np.arange(size, dtype=np.float32)
        (actual,) = run_onnx(model, [x])
        np.testing.assert_array_equal(actual, function(jnp.asarray(x)))


@pytest.mark.parametrize("mode", ["clip", "fill"])
@pytest.mark.parametrize("row", [0, 2, 4, 9])
def test_one_row_is_read_as_often_as_an_unknown_size(row: int, mode: str) -> None:
    def function(x: jax.Array) -> jax.Array:
        rows = jnp.broadcast_to(jnp.int32(row), (x.shape[1], 1))
        numbers = lax.GatherDimensionNumbers((1,), (0,), (0,))
        return lax.gather(x, rows, numbers, (1, x.shape[1]), mode=mode)

    model = to_onnx(function, [(5, "T")])
    for size in (1, 3, 6):
        x = np.arange(5 * size, dtype=np.float32).reshape(5, size)
        (actual,) = run_onnx(model, [x])
        np.testing.assert_array_equal(actual, function(jnp.asarray(x)))


def test_operators_broadcast_without_a_copy() -> None:
    def replace(x: jax.Array, row: jax.Array) -> jax.Array:
        fallback = jnp.broadcast_to(row, x.shape)
        return lax.select(x > 0, x, fallback) + lax.full_like(x, 2)

    model = to_onnx(replace, [("B", 4), (4,)])
    assert _operators(model) == ["Greater", "Where", "Add"]
    x = np.random.default_rng(0).normal(size=(3, 4)).astype(np.float32)
    row = np.arange(4, dtype=np.float32)
    (actual,) = run_onnx(model, [x, row])
    np.testing.assert_array_equal(actual, replace(x, row))


def test_a_copy_stays_if_it_decides_the_shape() -> None:
    def repeat(x: jax.Array, row: jax.Array) -> jax.Array:
        return jnp.broadcast_to(row, (x.shape[0], 4)) + 1

    model = to_onnx(repeat, [("B", 4), (4,)])
    assert "Expand" in _operators(model)
    row = np.arange(4, dtype=np.float32)
    for size in (1, 3):
        (actual,) = run_onnx(model, [np.zeros((size, 4), np.float32), row])
        assert actual.shape == (size, 4)


def test_several_symbolic_axes() -> None:
    def split_heads(x: jax.Array) -> jax.Array:
        batch, length, features = x.shape
        return x.reshape(batch, length, 2, features // 2)

    def join_heads(x: jax.Array) -> jax.Array:
        return x.reshape(*x.shape[:2], -1)

    model = to_onnx(lambda x: join_heads(split_heads(x)) + 1, [("B", "T", 6)])
    # The two layout changes cancel each other.
    assert _operators(model) == ["Add"]
    model = to_onnx(lambda x: split_heads(x).swapaxes(1, 2), [("B", "T", 6)])
    assert _operators(model) == ["Reshape", "Transpose"]
    model = to_onnx(lambda x: join_heads(x.swapaxes(1, 2)), [("B", 2, "T", 3)])
    assert _operators(model) == ["Transpose", "Reshape"]
    x = np.arange(120, dtype=np.float32).reshape(5, 2, 4, 3)
    (actual,) = run_onnx(model, [x])
    np.testing.assert_array_equal(actual, join_heads(x.swapaxes(1, 2)))


@pytest.mark.parametrize(
    "function",
    [
        lambda x: x.reshape(x.shape[0], 2, 2),
        lambda x: x.reshape(-1),
        lambda x: x.reshape(2, -1, 2),
    ],
)
def test_reshape_of_an_empty_batch(function: Callable[[Any], Any]) -> None:
    model = to_onnx(function, [("B", 4)])
    for size in (0, 3):
        x = np.zeros((size, 4), np.float32)
        (actual,) = run_onnx(model, [x])
        assert actual.shape == function(x).shape


def test_indices_that_only_the_run_knows_are_still_checked() -> None:
    model = to_onnx(lambda x, i: x[i], [("B", 4), jax.ShapeDtypeStruct((), np.int32)])
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    for index in (-9, -1, 0, 2, 9):
        (actual,) = run_onnx(model, [x, np.int32(index)])
        np.testing.assert_array_equal(actual, jnp.asarray(x)[index])
