# tests/extra_tests/faithful/test_interpolation.py

"""``jnp.interp`` for every kind of table, and interpolation in images.

NumPy gives the expected values for tables, because JAX returned NaN next to
infinite numbers before version 0.12.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.scipy.ndimage import map_coordinates
import numpy as np
import pytest

from jax2onnx import to_onnx
from tests.extra_tests.helpers.runtime import assert_matches_jax, run_onnx

_INF = np.inf
_X = np.array(
    [-_INF, -5, -1, 0, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 7, _INF, np.nan], np.float32
)
_TABLES: dict[str, tuple[list[float], list[float]]] = {
    "increasing": ([0, 1, 2, 3], [1, 5, -2, 4]),
    "repeated positions": ([0, 0, 1, 1, 1], [1, 2, 3, 4, 5]),
    "one position": ([1, 1], [3, 4]),
    "open ends": ([-_INF, 0, 1, _INF], [1, 2, 3, 4]),
    "open ends and a step": ([-_INF, -1, -1, 2, _INF], [1, 1, 3, 4, 7]),
    "infinite values": ([0, 1, 2, 3], [1, _INF, 2, -_INF]),
    "a missing value": ([0, 1, 2], [1, np.nan, 2]),
}


@pytest.mark.parametrize("constant", [True, False])
@pytest.mark.parametrize("name", list(_TABLES))
def test_table(name: str, constant: bool) -> None:
    xp, fp = (np.array(values, np.float32) for values in _TABLES[name])
    if constant:
        inputs = [_X]
        model = to_onnx(lambda x: jnp.interp(x, xp, fp), [_X.shape])
    else:
        inputs = [_X, xp, fp]
        model = to_onnx(
            lambda x, xp, fp: jnp.interp(x, xp, fp), [value.shape for value in inputs]
        )
    for optimize in (True, False):
        (actual,) = run_onnx(model, inputs, optimize=optimize)
        np.testing.assert_allclose(actual, np.interp(_X, xp, fp), rtol=1e-6)


_OPTIONS: dict[str, Callable[..., Any]] = {
    "left": lambda x, xp, fp: jnp.interp(x, xp, fp, left=-1.0),
    "right": lambda x, xp, fp: jnp.interp(x, xp, fp, right=fp[0]),
    "both": lambda x, xp, fp: jnp.interp(x, xp, fp, left=-1, right=7),
    "extrapolate": lambda x, xp, fp: jnp.interp(x, xp, fp, "extrapolate"),
    "period": lambda x, xp, fp: jnp.interp(x, xp, fp, period=2.5),
    "vmap over positions": lambda x, xp, fp: jax.vmap(lambda x: jnp.interp(x, xp, fp))(
        x
    ),
    "vmap over tables": lambda x, xp, fp: jax.vmap(
        lambda fp: jnp.interp(x, xp, fp), out_axes=1
    )(jnp.stack([fp, 2 * fp, -fp])),
    "one position": lambda x, xp, fp: jnp.interp(x[0, 1], xp, fp),
}


@pytest.mark.parametrize("types", [(np.float32,) * 3, (np.int32, np.int32, np.int32)])
@pytest.mark.parametrize("name", list(_OPTIONS))
def test_options(name: str, types: tuple[Any, Any, Any]) -> None:
    if name == "period":
        # JAX 0.10 confuses ``period`` with ``left`` of an earlier call.
        jax.clear_caches()
    values = ([[-1, 0, 0.5], [1, 2.6, 4]], [0, 1, 3], [2, 10, -30])
    inputs = [np.array(value, dtype) for value, dtype in zip(values, types)]
    assert_matches_jax(_OPTIONS[name], *inputs, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("mode", ["constant", "nearest", "wrap", "mirror", "reflect"])
def test_points_outside_of_an_image(mode: str, order: int) -> None:
    image = np.arange(20, dtype=np.float32).reshape(4, 5)
    points = np.array(
        [[-7.3, -0.4, 0, 1.2, 3.4, 9], [2, 4.6, -1.8, 3.3, 11, -6]], np.float32
    )
    assert_matches_jax(
        lambda image, points: map_coordinates(
            image, list(points), order, mode=mode, cval=0.5
        ),
        image,
        points,
        rtol=1e-5,
        atol=1e-5,
    )
