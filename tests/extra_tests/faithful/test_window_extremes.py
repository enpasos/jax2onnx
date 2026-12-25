# tests/extra_tests/faithful/test_window_extremes.py

"""``lax.reduce_window`` with ``max`` or ``min`` over any axes and types."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
import pytest
from flax.linen import pooling
from jax import lax

from tests.extra_tests.helpers.runtime import assert_matches_jax

_WINDOWS: dict[str, tuple[tuple[int, ...], dict[str, Any]]] = {
    "images": ((2, 6, 7, 3), {"window": (1, 3, 3, 1), "strides": (1, 2, 2, 1)}),
    "first_axis": ((5, 4), {"window": (2, 1)}),
    "same_padding": ((2, 6, 7, 3), {"window": (1, 3, 2, 1), "padding": "SAME"}),
    "volumes": ((2, 4, 5, 6, 2), {"window": (1, 2, 3, 2, 1)}),
    "four_axes": ((4, 5, 4, 3), {"window": (2, 3, 2, 2)}),
    "wide_padding": ((5,), {"window": (2,), "padding": ((3, 2),)}),
    "dilated": ((3, 9, 2), {"window": (1, 3, 1), "window_dilation": (1, 2, 1)}),
}


@pytest.mark.parametrize("dtype", ["float32", "int32", "int8", "uint8"])
@pytest.mark.parametrize("largest", [True, False], ids=["max", "min"])
@pytest.mark.parametrize("case", _WINDOWS)
def test_window_extremes(case: str, largest: bool, dtype: str) -> None:
    if case == "wide_padding" and dtype == "float32":
        pytest.skip("ONNX Runtime returns the lowest finite number instead of -inf")
    shape, options = _WINDOWS[case]
    options = dict(options)
    window = options.pop("window")
    strides = options.pop("strides", (1,) * len(window))
    padding = options.pop("padding", "VALID")
    floating = dtype.startswith("float")
    limits = np.finfo(dtype) if floating else np.iinfo(dtype)
    start: Any = limits.min if largest else limits.max
    if floating:
        start = -np.inf if largest else np.inf
    rng = np.random.default_rng(0)
    x = rng.integers(0 if dtype[0] == "u" else -50, 50, shape).astype(dtype)

    def extreme(x: jax.Array) -> jax.Array:
        return lax.reduce_window(
            x,
            np.asarray(start, dtype),
            lax.max if largest else lax.min,
            window,
            strides,
            padding,
            **options,
        )

    assert_matches_jax(extreme, x)


@pytest.mark.parametrize("name", ["max_pool", "min_pool", "avg_pool"])
def test_mapped_pooling_layers(name: str) -> None:
    images = np.random.default_rng(1).normal(size=(2, 1, 6, 6, 3)).astype(np.float32)
    pool = getattr(pooling, name)
    assert_matches_jax(jax.vmap(lambda x: pool(x, (2, 2), strides=(2, 2))), images)
