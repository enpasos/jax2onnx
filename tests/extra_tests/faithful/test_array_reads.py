# tests/extra_tests/faithful/test_array_reads.py

"""Reads of array windows with ``lax.gather`` and ``x[indices]``."""

from __future__ import annotations

from typing import Any

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax


def _random_gather(
    seed: int,
) -> tuple[np.ndarray, np.ndarray, lax.GatherDimensionNumbers, list[int]]:
    """An operand, start indices, and a layout of the windows."""
    generator = np.random.default_rng(seed)
    shape = generator.integers(1, 5, generator.integers(1, 5)).tolist()
    axes = generator.permutation(len(shape)).tolist()
    shared = tuple(sorted(axes[: generator.integers(0, min(3, len(axes)))]))
    axes = [axis for axis in axes if axis not in shared]
    named = tuple(axes[: generator.integers(1, len(axes) + 1)])
    collapsed = tuple(sorted(axis for axis in named if generator.random() < 0.6))
    sizes = []
    for axis, size in enumerate(shape):
        if axis in (*collapsed, *shared):
            sizes.append(1)
        elif axis in named or generator.random() < 0.2:
            sizes.append(int(generator.integers(1, size + 1)))
        else:
            sizes.append(size)
    # The indices list the shared axes in any order, between axes of their own.
    counted: list[int | None] = [*shared, *[None] * generator.integers(0, 3)]
    counted = [counted[index] for index in generator.permutation(len(counted))]
    batch = [
        int(generator.integers(1, 4)) if axis is None else shape[axis]
        for axis in counted
    ]
    windows = len(shape) - len(collapsed) - len(shared)
    rank = len(batch) + windows
    numbers = lax.GatherDimensionNumbers(
        offset_dims=tuple(sorted(generator.permutation(rank)[:windows].tolist())),
        collapsed_slice_dims=collapsed,
        start_index_map=named,
        operand_batching_dims=shared,
        start_indices_batching_dims=tuple(counted.index(axis) for axis in shared),
    )
    x = generator.permutation(int(np.prod(shape))).reshape(shape).astype(np.float32)
    indices = generator.integers(-2, 6, (*batch, len(named)), dtype=np.int32)
    return x, indices, numbers, sizes


@pytest.mark.parametrize("seed", range(40))
def test_gather_with_any_layout_matches_jax(seed: int) -> None:
    x, indices, numbers, sizes = _random_gather(seed)
    mode = list(lax.GatherScatterMode)[seed % 2]
    assert mode.name in {"CLIP", "FILL_OR_DROP"}

    def gather(x: jax.Array, indices: Any) -> jax.Array:
        return lax.gather(x, indices, numbers, sizes, mode=mode)

    assert_matches_jax(gather, x, indices)
    assert_matches_jax(lambda x: gather(x, indices), x)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint32, np.int16])
@pytest.mark.parametrize("mode", ["clip", "fill"])
def test_type_of_the_positions(dtype: Any, mode: str) -> None:
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    positions = np.array([2, 0, np.iinfo(dtype).max], dtype)
    assert_matches_jax(lambda x, i: jnp.take(x, i, axis=0, mode=mode), x, positions)


def test_complex_fill_value() -> None:
    x = np.arange(6, dtype=np.float32).reshape(3, 2)

    def read(x: jax.Array, positions: Any) -> tuple[jax.Array, jax.Array]:
        values = lax.complex(x, -x).at[positions].get(mode="fill", fill_value=1 + 2j)
        return values.real, values.imag

    assert_matches_jax(read, x, np.array([1, 7], np.int32))


def test_binary_search_in_a_batch() -> None:
    generator = np.random.default_rng(0)
    table = np.sort(generator.normal(size=(5, 9)), axis=1).astype(np.float32)
    values = generator.normal(size=(5, 4)).astype(np.float32)
    search = jax.vmap(jax.jit(lambda table, x: jnp.searchsorted(table, x)))
    assert_matches_jax(lambda table, x: search(table, x), table, values)
    interpolate = jax.vmap(jax.jit(lambda table, x: jnp.interp(x, table, table**2)))
    assert_matches_jax(lambda table, x: interpolate(table, x), table, values, rtol=1e-5)


def test_windows_of_a_batch_with_a_symbolic_size() -> None:
    x = np.arange(120, dtype=np.float32).reshape(4, 5, 6)
    starts = np.array([[0, 1], [2, 9], [-3, 2], [1, 1]], np.int32)

    def crop(image: jax.Array, start: jax.Array) -> jax.Array:
        return lax.dynamic_slice(image, start, (2, 3))

    assert_matches_jax(
        lambda x, starts: jax.vmap(crop)(x, starts),
        x,
        starts,
        specs=[("B", 5, 6), jax.ShapeDtypeStruct(("B", 2), np.int32)],
    )
