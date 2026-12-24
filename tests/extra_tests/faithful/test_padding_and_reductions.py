# tests/extra_tests/faithful/test_padding_and_reductions.py

"""Padding modes and reductions of ``jax.numpy`` that ONNX defines differently."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax

_X = np.random.default_rng(0).normal(size=(3, 5)).astype(np.float32)
_INTEGERS = np.array([[7, -3, 2, 100], [-7, 3, 5, 127]], np.int8)

_PADDING: dict[str, dict[str, Any]] = {
    "constant": dict(constant_values=2),
    "constant for each side": dict(constant_values=((1, 2), (3, 4))),
    "edge": {},
    "empty": {},
    "linear_ramp": dict(end_values=1.5),
    "maximum": {},
    "mean": {},
    "mean of a part": dict(stat_length=2),
    "median": {},
    "minimum": {},
    "reflect": {},
    "odd reflect": dict(reflect_type="odd"),
    "symmetric": {},
    "odd symmetric": dict(reflect_type="odd"),
    "wrap": {},
}


# ``empty`` may contain anything.
@pytest.mark.parametrize("name", [name for name in _PADDING if name != "empty"])
@pytest.mark.parametrize("width", [((1, 2), (0, 3)), ((4, 0), (7, 12))])
def test_padding_matches_jax(name: str, width: Any) -> None:
    mode = {"mean of a part": "mean", "constant for each side": "constant"}.get(
        name, name.removeprefix("odd ")
    )
    assert_matches_jax(lambda x: jnp.pad(x, width, mode=mode, **_PADDING[name]), _X)


@pytest.mark.parametrize("mode", ["constant", "edge", "reflect", "symmetric", "wrap"])
def test_padding_accepts_a_symbolic_batch(mode: str) -> None:
    assert_matches_jax(
        lambda x: jnp.pad(x, ((0, 0), (2, 3)), mode=mode), _X, specs=[("B", 5)]
    )


_REDUCTIONS: dict[str, Callable[[jax.Array], Any]] = {
    "sum": jnp.sum,
    "sum of an axis": lambda x: jnp.sum(x, axis=1),
    "prod": lambda x: jnp.prod(x, axis=0),
    "mean": lambda x: jnp.mean(x, axis=1),
    "var": jnp.var,
    "std": lambda x: jnp.std(x, axis=0, ddof=1),
    "max": lambda x: jnp.max(x, axis=0),
    "min": lambda x: jnp.min(x, initial=-5),
    "median": lambda x: jnp.median(x, axis=1),
    "quantile": lambda x: jnp.quantile(x.astype(jnp.float32), 0.3, axis=1),
    "sum of a selection": lambda x: jnp.sum(x, axis=1, where=x > 2),
    "mean of a selection": lambda x: jnp.mean(x, axis=1, where=x > 2),
    "max of a selection": lambda x: jnp.max(x, axis=0, where=x < 6, initial=-9),
    "any": lambda x: jnp.any(x > 100, axis=1),
    "all": lambda x: jnp.all(x > -7, axis=0),
    "argmax": lambda x: jnp.argmax(x, axis=1),
    "argmin": jnp.argmin,
    "cumsum": lambda x: jnp.cumsum(x, axis=1),
    "cumprod": lambda x: jnp.cumprod(x, axis=1),
    "logsumexp": lambda x: jax.nn.logsumexp(x.astype(jnp.float32), axis=1),
    "ptp": lambda x: jnp.ptp(x, axis=1),
    "count_nonzero": lambda x: jnp.count_nonzero(x > 2, axis=0),
}


@pytest.mark.parametrize("dtype", [np.int8, np.int32, np.float16, np.float32])
@pytest.mark.parametrize("name", list(_REDUCTIONS))
def test_reductions_match_jax(name: str, dtype: Any) -> None:
    assert_matches_jax(_REDUCTIONS[name], _INTEGERS.astype(dtype))


@pytest.mark.parametrize("name", ["sum", "prod", "max", "min", "mean"])
def test_the_type_of_a_reduction_of_booleans(name: str) -> None:
    function = getattr(jnp, name)
    assert_matches_jax(lambda x: function(x > 2, axis=1), _INTEGERS)


_ARITHMETIC: dict[str, Callable[[jax.Array, jax.Array], Any]] = {
    "add": jnp.add,
    "multiply": jnp.multiply,
    "floor_divide": jnp.floor_divide,
    "remainder": jnp.remainder,
    "fmod": jnp.fmod,
    "true_divide": jnp.true_divide,
    "power": lambda x, y: jnp.power(x, jnp.abs(y) % 4),
    "clip": lambda x, y: jnp.clip(x, 2, y),
    "abs": lambda x, y: jnp.abs(x),
    "sign": lambda x, y: jnp.sign(y),
    "maximum": jnp.maximum,
}


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int32, np.float32])
@pytest.mark.parametrize("name", list(_ARITHMETIC))
def test_arithmetic_wraps_and_rounds_like_jax(name: str, dtype: Any) -> None:
    x = np.array([7, -7, 7, -7, 127, -128, 100, 0], np.int8).astype(dtype)
    y = np.array([3, 3, -3, -3, 2, -1, 100, 5], np.int8).astype(dtype)
    assert_matches_jax(_ARITHMETIC[name], x, y)
