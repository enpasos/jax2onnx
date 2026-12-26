# tests/extra_tests/faithful/test_sums_and_quotients.py

"""Sums of probabilities, quotients and signs are right for every number."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx import onnx_function, to_onnx
from tests.extra_tests.helpers.runtime import (
    assert_matches_jax,
    op_types,
    run_onnx,
)

_DTYPES = [np.float16, np.float32, np.float64]
_INF = np.inf
_LOG_PROBABILITIES = [
    [-_INF, -200.0, -201.0],
    [-_INF, -1000.0, -_INF],
    [-1.0, -_INF, -_INF],
    [-_INF, -_INF, -_INF],
    [900.0, 901.0, -_INF],
    [_INF, 1.0, -_INF],
    [np.nan, 1.0, -_INF],
]


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "function",
    [
        lambda x: jax.nn.logsumexp(x, axis=1),
        lambda x: jax.nn.logsumexp(x, axis=(0, -1), keepdims=True),
        lambda x: jax.nn.logsumexp(x[0]),
        lambda x: jax.nn.logsumexp(x, axis=1, where=jnp.array([True, True, False])),
        lambda x: jax.scipy.special.logsumexp(x, axis=-1),
        lambda x: jax.nn.logmeanexp(x, axis=1),
        jax.vmap(lambda x: jax.nn.logsumexp(x)),
        lambda x: jax.vmap(lambda y: jax.nn.logsumexp(y, axis=0), in_axes=1)(x),
    ],
)
def test_sums_of_masked_log_probabilities(
    function: Callable[..., Any], dtype: Any
) -> None:
    with jax.enable_x64(dtype == np.float64):
        assert_matches_jax(function, np.array(_LOG_PROBABILITIES, dtype))


def test_log_sums_of_integers_and_empty_arrays() -> None:
    assert_matches_jax(lambda x: jax.nn.logsumexp(x), np.array([1, 5, 2], np.int32))
    empty = np.zeros((0, 3), np.float32)
    assert_matches_jax(lambda x: jax.nn.logsumexp(x, axis=0), empty)
    symbolic = [jax.ShapeDtypeStruct(("B", 3), np.float32)]
    for rows in (empty, np.ones((4, 3), np.float32)):
        assert_matches_jax(lambda x: jax.nn.logsumexp(x, axis=0), rows, specs=symbolic)


@pytest.mark.parametrize("shape", [(0, 3), (2, 0), (0,)])
@pytest.mark.parametrize(
    "mean",
    [
        lambda x: jnp.mean(x),
        lambda x: jnp.mean(x, axis=0),
        lambda x: jnp.mean(x, axis=-1, keepdims=True),
        lambda x: jnp.mean(x.astype(jnp.int32), axis=0),
        lambda x: jnp.var(x, axis=0),
    ],
)
def test_the_mean_of_no_numbers_is_nan(
    mean: Callable[..., Any], shape: tuple[int, ...]
) -> None:
    assert_matches_jax(mean, np.zeros(shape, np.float32))


_WITH_EMPTY_CONSTANTS = [
    lambda x, empty: x + empty,
    lambda x, empty: x - empty,
    lambda x, empty: x * empty,
    lambda x, empty: x / empty,
    lambda x, empty: empty + x,
    lambda x, empty: empty - x,
    lambda x, empty: empty * x,
    lambda x, empty: empty / x,
]


@pytest.mark.parametrize("function", _WITH_EMPTY_CONSTANTS)
def test_arithmetic_with_empty_constants(function: Callable[..., Any]) -> None:
    """ONNX Runtime before 1.27 removes the operator beside an empty constant."""
    column, grown = np.zeros((1, 0), np.float32), np.zeros((3, 0), np.float32)
    row, number = np.zeros((2, 0), np.float32), np.ones((1, 1), np.float32)

    # The array on the other side is an input or a result, and keeps its size or grows.
    for x, empty in ((row, column), (number, grown), (number[0], grown)):
        for before in (lambda x: x, lambda x: jnp.exp(x)):
            model = assert_matches_jax(lambda x: function(before(x), empty), x)
            assert not op_types(model) & {"Add", "Sub", "Mul", "Div"}

    # The size of the batch is unknown.
    symbolic = [jax.ShapeDtypeStruct(("B", 0), np.float32)]
    for batch in (0, 1, 2):
        x = np.zeros((batch, 0), np.float32)
        for before in (lambda x: x, lambda x: jnp.exp(x)):
            assert_matches_jax(
                lambda x: jnp.abs(function(before(x), column)), x, specs=symbolic
            )


def _combine_with_empty_constant(x: Any) -> Any:
    empty = np.zeros((1, 0), np.float32)
    return empty / ((x - empty) * empty) + empty


@onnx_function
def _combine_in_function(x: Any) -> Any:
    return _combine_with_empty_constant(x)


def test_empty_constants_in_bodies() -> None:
    x = np.zeros((2, 0), np.float32)
    assert_matches_jax(lambda x: _combine_in_function(x), x)
    assert_matches_jax(
        lambda x, flag: jax.lax.cond(
            flag, lambda: _combine_with_empty_constant(x), lambda: x
        ),
        x,
        np.bool_(True),
    )
    assert_matches_jax(
        lambda x: jax.lax.scan(
            lambda carry, _: (_combine_with_empty_constant(carry), carry), x, None, 3
        ),
        x,
    )


def test_statistics_of_a_batch_without_features() -> None:
    symbolic = [jax.ShapeDtypeStruct(("B", 0), np.float32)]
    for batch in (1, 4):
        x = np.zeros((batch, 0), np.float32)
        for function in (
            lambda x: jnp.var(x, axis=0),
            lambda x: x - jnp.mean(x, axis=0),
            lambda x: (x - jnp.mean(x, axis=0)) / jnp.std(x, axis=0),
        ):
            assert_matches_jax(function, x, specs=symbolic)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "divide",
    [
        lambda x, y: jnp.floor_divide(x, y),
        lambda x, y: x // y,
        lambda x, y: jnp.divmod(x, y),
    ],
)
def test_floor_division_of_floats(divide: Callable[..., Any], dtype: Any) -> None:
    """The quotient 1.0 / 0.1 is 10, but 1.0 // 0.1 is 9 because 0.1 > 1 / 10."""
    x = np.arange(-300, 300).astype(dtype) / dtype(10)
    special = np.array([0.0, 1.5, -1.5, _INF, -_INF, np.nan, 1e-3, 1e4], dtype)
    left, right = (part.ravel() for part in np.meshgrid(special, special))
    rng = np.random.default_rng(0)
    x = np.concatenate([x, -x, left, rng.uniform(-50, 50, 500).astype(dtype)])
    y = np.full(1200, dtype(0.1))
    y = np.concatenate([y, right, rng.uniform(-3, 3, 500).astype(dtype)])
    # ONNX Runtime keeps intermediate results of float16 in float32.
    rtol = float(np.finfo(dtype).eps) if dtype == np.float16 else 0.0
    with jax.enable_x64(dtype == np.float64):
        assert_matches_jax(divide, x, y, rtol=rtol, atol=0.0)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_round_moves_ties_away_from_zero(dtype: Any) -> None:
    """This includes the neighbours of a tie and the sign of a zero."""
    # Above, every number is an integer.
    last = 2.0 ** np.finfo(dtype).nmant
    ties = np.concatenate([np.arange(-20, 20), [-last, last - 1]]).astype(dtype)
    ties += dtype(0.5)
    neighbours = [np.nextafter(ties, dtype(end)) for end in (_INF, -_INF)]
    others = np.array([0.0, -0.0, _INF, -_INF, np.nan, last + 1, 0.2, -0.2], dtype)
    x = np.concatenate([ties, *neighbours, others])
    with jax.enable_x64(dtype == np.float64):
        model = assert_matches_jax(lambda x: jax.lax.round(x), x, rtol=0.0, atol=0.0)
        expected = np.asarray(jax.lax.round(jnp.asarray(x)))
    (actual,) = run_onnx(model, [x])
    known = ~np.isnan(x)
    np.testing.assert_array_equal(
        np.signbit(actual[known]), np.signbit(expected[known])
    )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_copysign_reads_the_sign_of_zero_and_infinity(dtype: Any) -> None:
    y = np.array([0.0, -0.0, 2.0, -2.0, _INF, -_INF, 1e-5, -1e-5], dtype)
    x = np.array([[3.0], [-3.0], [_INF], [np.nan]], dtype)
    with jax.enable_x64(dtype == np.float64):
        assert_matches_jax(lambda x, y: jnp.copysign(x, y), x, y)


@pytest.mark.parametrize("dtype", [np.int32, np.uint8, np.bool_, np.complex64])
def test_isfinite_takes_every_type(dtype: Any) -> None:
    x = np.array([0, 1, 100]).astype(dtype)
    if dtype == np.complex64:
        x = np.array([1 + 2j, complex(1, _INF), complex(np.nan, 1)], dtype)
    assert_matches_jax(lambda x: jnp.isfinite(x), x)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_squareplus_keeps_small_results(dtype: Any) -> None:
    """``x + sqrt(x**2 + 4)`` loses them, as JAX itself did before 0.12."""
    x = np.array([-_INF, -200.0, -30.0, -1.0, -0.0, 0.5, 200.0, _INF], dtype)
    with jax.enable_x64(dtype == np.float64):
        model = to_onnx(lambda x: jax.nn.squareplus(x), [jnp.asarray(x)])
    size = np.abs(x.astype(np.float64))
    total = size + np.sqrt(size**2 + 4)
    expected = np.where(x < 0, 4 / total, total) / 2
    (actual,) = run_onnx(model, [x])
    assert actual.dtype == dtype
    np.testing.assert_allclose(actual, expected, rtol=8 * float(np.finfo(dtype).eps))
