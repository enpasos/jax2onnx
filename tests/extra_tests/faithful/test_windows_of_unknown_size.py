# tests/extra_tests/faithful/test_windows_of_unknown_size.py

"""Reads and updates of windows whose size is unknown during the export."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest

from jax2onnx import to_onnx
from tests.extra_tests.helpers.runtime import run_onnx


def _assert_matches(
    function: Callable[[jax.Array], jax.Array],
    shape: Sequence[int | str],
    *sizes: Sequence[int],
) -> onnx.ModelProto:
    """Export once with unknown sizes, and run the model with arrays of all ``sizes``."""
    model = to_onnx(function, [tuple(shape)])
    for size in sizes:
        x = np.random.default_rng(0).normal(size=size).astype(np.float32)
        expected = np.asarray(function(jnp.asarray(x)))
        (result,) = run_onnx(model, [x])
        assert result.shape == expected.shape
        np.testing.assert_allclose(result, expected, rtol=1e-6)
    return model


def _window_of_each_row(x: jax.Array) -> jax.Array:
    starts = jnp.argmax(x[:, :, 0], axis=1) % 2
    length = x.shape[1] - 1
    return jax.vmap(lambda row, i: lax.dynamic_slice_in_dim(row, i, length))(x, starts)


@pytest.mark.parametrize(
    "function",
    [
        lambda x: x[::2, 1:],
        lambda x: x[1:, ::-2],
        lambda x: x[jnp.asarray([0, 2]), 1:],
        lambda x: x[1:, :, jnp.asarray([0, 2])],
        lambda x: x[:-1, ::2, 3],
        _window_of_each_row,
        lambda x: x.at[::2, 1:].set(0.0),
        lambda x: x.at[jnp.asarray([0, 1]), 1:].add(x[:1, 1:]),
    ],
)
def test_one_axis_has_positions_and_another_an_unknown_window(
    function: Callable[[jax.Array], jax.Array],
) -> None:
    _assert_matches(function, ("A", "B", 4), (3, 2, 4), (4, 5, 4), (5, 3, 4))


@pytest.mark.parametrize(
    "function",
    [
        lambda x: x[:, None, :-1],
        lambda x: x[None, :-1:2],
        lambda x: jnp.expand_dims(x[:-1], (1, 3)),
        lambda x: jax.vmap(lambda row: row[None, 1:])(x),
    ],
)
def test_a_new_axis_of_an_empty_array(
    function: Callable[[jax.Array], jax.Array],
) -> None:
    _assert_matches(function, ("A", "B"), (1, 3), (3, 1), (1, 1), (2, 4))


def _random_index(generator: np.random.Generator, rank: int) -> tuple[Any, ...]:
    def bound() -> int | None:
        return None if generator.random() < 0.4 else int(generator.integers(-4, 5))

    index: list[Any] = []
    for _ in range(rank):
        kind = generator.random()
        if kind < 0.15:
            index.append(None)
        if kind < 0.3:
            index.append(slice(None))
        elif kind < 0.5:
            index.append(int(generator.integers(-3, 4)))
        else:
            step = generator.choice([1, 1, 2, 3, -1, -2])
            index.append(slice(bound(), bound(), int(step)))
    return tuple(index)


@pytest.mark.parametrize("is_update", [False, True], ids=["read", "update"])
@pytest.mark.parametrize("seed", range(25))
def test_random_windows_match_jax(seed: int, is_update: bool) -> None:
    generator = np.random.default_rng(seed)
    names = [name for name in "ABC" if generator.random() < 0.8] or ["A"]
    index = _random_index(generator, len(names))

    def function(x: jax.Array) -> jax.Array:
        return x.at[index].multiply(x[index] + 1) if is_update else x[index]

    sizes = [generator.integers(1, 8, size=len(names)) for _ in range(5)]
    _assert_matches(function, names, *([1] * len(names), *sizes))
