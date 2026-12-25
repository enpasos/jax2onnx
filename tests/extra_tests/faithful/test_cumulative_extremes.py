# tests/extra_tests/faithful/test_cumulative_extremes.py

"""Cumulative maxima and minima for all types, axes and sizes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax

_EXTREMES = [jax.lax.cummax, jax.lax.cummin]


def _numbers(shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    rng = np.random.default_rng(0)
    if np.issubdtype(dtype, np.floating):
        return rng.normal(size=shape).astype(dtype)
    limits = np.iinfo(dtype)
    return rng.integers(limits.min, limits.max, shape, dtype, endpoint=True)


@pytest.mark.parametrize("extreme", _EXTREMES)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize(
    "dtype", [np.float16, np.float32, np.int8, np.uint32, np.int64]
)
def test_types_and_axes(
    dtype: Any, axis: int, reverse: bool, extreme: Callable[..., jax.Array]
) -> None:
    x = _numbers((2, 3, 4), dtype)
    with jax.enable_x64(dtype == np.int64):
        assert_matches_jax(lambda x: extreme(x, axis=axis, reverse=reverse), x)


@pytest.mark.parametrize("extreme", _EXTREMES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("batch", [0, 1, 5])
def test_batches_of_unknown_size(
    batch: int, axis: int, extreme: Callable[..., jax.Array]
) -> None:
    x = _numbers((batch, 3), np.float32)
    symbolic = [jax.ShapeDtypeStruct(("B", 3), np.float32)]
    assert_matches_jax(lambda x: extreme(x, axis=axis), x, specs=symbolic)


@pytest.mark.parametrize("extreme", _EXTREMES)
@pytest.mark.parametrize("shape", [(0,), (2, 0), (0, 2)])
def test_empty_arrays(
    shape: tuple[int, ...], extreme: Callable[..., jax.Array]
) -> None:
    assert_matches_jax(lambda x: extreme(x, axis=0), np.zeros(shape, np.float32))
