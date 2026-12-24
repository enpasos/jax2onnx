# tests/extra_tests/faithful/test_neighbouring_numbers.py

"""``nextafter``, ``spacing`` and ``frexp`` are exact for every magnitude.

NumPy gives the expected values, because JAX treats subnormal numbers as zero
on the CPU.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx import to_onnx
from tests.extra_tests.helpers.runtime import run_onnx

_DTYPES = [np.float16, np.float32, np.float64]


def _numbers(dtype: Any) -> np.ndarray:
    """All powers of two with their neighbours, random and special numbers."""
    if dtype is np.float16:
        return np.arange(2**16, dtype=np.uint16).view(np.float16)
    info = np.finfo(dtype)
    integer = {4: np.uint32, 8: np.uint64}[info.bits // 8]
    exponents = np.arange(info.minexp - info.nmant, info.maxexp)
    powers = np.ldexp(np.ones(exponents.size, dtype), exponents)
    near = powers.view(integer)[:, None] + np.arange(-3, 4).astype(integer)
    random = np.random.default_rng(0).integers(0, np.iinfo(integer).max, 5000, integer)
    values = np.concatenate([near.ravel(), random]).view(dtype)
    special = np.array([0.0, np.inf, np.nan, info.max, info.tiny], dtype)
    return np.concatenate([values, -values, special, -special])


def _export_and_run(function: Callable[..., Any], *inputs: np.ndarray) -> list[Any]:
    with jax.enable_x64(inputs[0].dtype == np.float64):
        model = to_onnx(function, [jnp.asarray(value) for value in inputs])
    actual = run_onnx(model, inputs)
    for got, plain in zip(actual, run_onnx(model, inputs, optimize=False), strict=True):
        np.testing.assert_array_equal(got, plain)
    return actual


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("target", ["inf", "-inf", "zero", "other", "same", "nan"])
def test_nextafter(target: str, dtype: Any) -> None:
    x = _numbers(dtype)
    targets = {
        "zero": np.zeros_like(x),
        "other": np.random.default_rng(1).permutation(x),
        "same": x,
    }
    y = targets[target] if target in targets else np.full_like(x, float(target))
    (actual,) = _export_and_run(lambda x, y: jnp.nextafter(x, y), x, y)
    with np.errstate(all="ignore"):
        np.testing.assert_array_equal(actual, np.nextafter(x, y))


@pytest.mark.parametrize("dtype", _DTYPES)
def test_spacing(dtype: Any) -> None:
    x = _numbers(dtype)
    x = x[np.abs(x) != np.finfo(dtype).max]
    (actual,) = _export_and_run(lambda x: jnp.spacing(x), x)
    with np.errstate(all="ignore"):
        expected = np.spacing(x)
    if dtype is not np.float16:
        # NumPy returns a positive number for -0.0, and JAX a negative one.
        expected = np.copysign(expected, x)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_frexp(dtype: Any) -> None:
    x = _numbers(dtype)
    mantissa, exponent = _export_and_run(lambda x: jnp.frexp(x), x)
    expected_mantissa, expected_exponent = np.frexp(x)
    np.testing.assert_array_equal(mantissa, expected_mantissa)
    np.testing.assert_array_equal(exponent, expected_exponent)


def test_functions_of_integers() -> None:
    x = np.array([-9, -1, 0, 1, 8, 1000], np.int32)
    for function in (lambda x: jnp.spacing(x), lambda x: jnp.frexp(x)):
        expected = jax.tree.leaves(function(jnp.asarray(x)))
        for got, want in zip(_export_and_run(function, x), expected, strict=True):
            assert got.dtype == want.dtype
            np.testing.assert_array_equal(got, want)
