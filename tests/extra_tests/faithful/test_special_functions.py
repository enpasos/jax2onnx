# tests/extra_tests/faithful/test_special_functions.py

"""Special functions agree with JAX in their whole range, not only near zero."""

from __future__ import annotations

from collections.abc import Callable
import itertools
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax

_REAL = [-1e6, -30.5, -3.0, -2.5, -1.0, -0.3, -1e-4, 0.0, 1e-4, 0.4, 1.0, 1.5]
_REAL += [2.0, 7.3, 12.0, 40.0, 171.5, 1e4, 1e6, np.inf, -np.inf, np.nan]
# JAX changed the results at zero and at infinity between two versions.
_NOT_ZERO = [value for value in _REAL if value != 0]
_POSITIVE = [1e-4, 0.02, 0.3, 0.5, 1.0, 1.7, 5.0, 11.0, 40.0, 150.0]
_UNIT = [0.0, 1e-5, 0.01, 0.2, 0.5, 0.77, 0.99, 0.99999, 1.0]

# The function, the values of its arguments and the tolerance in units of the
# precision of the dtype.
_FUNCTIONS: dict[str, tuple[Callable[..., Any], list[list[float]], float]] = {
    # ONNX Runtime 1.24 returns 1 for a float32 NaN.
    "erf": (jsp.erf, [_REAL[:-1]], 20),
    "erfc": (jsp.erfc, [_REAL], 100),
    "erfinv": (jsp.erfinv, [[-1.0, -0.99999, -0.4, *_UNIT, 1.5]], 200),
    "ndtri": (jsp.ndtri, [_UNIT], 100),
    "log_ndtr": (jsp.log_ndtr, [[-30.0, -8.0, -1.0, 0.0, 0.5, 3.0, 9.0]], 100),
    "gammaln": (jsp.gammaln, [_REAL], 200),
    "digamma": (jsp.digamma, [_NOT_ZERO], 500),
    "polygamma": (lambda x: jsp.polygamma(2, x), [[-1.5, -1.0, *_POSITIVE]], 500),
    "zeta": (
        jax.lax.zeta,
        [[0.5, 1.0, 1.5, 2.0, 3.0, 7.0], [-2.5, -2.0, 0.0, *_POSITIVE, 1e8]],
        500,
    ),
    "gammainc": (jsp.gammainc, [_POSITIVE, [0.0, *_POSITIVE]], 2000),
    "gammaincc": (jsp.gammaincc, [_POSITIVE, [0.0, *_POSITIVE]], 2000),
    "betainc": (jsp.betainc, [_POSITIVE, [0.3, 2.0, 60.0], _UNIT], 5000),
    "betaln": (jsp.betaln, [_POSITIVE, _POSITIVE], 500),
    "i0": (jsp.i0, [[-20.0, -3.0, 0.0, 0.5, 7.9, 8.1, 60.0]], 200),
    "i1e": (jsp.i1e, [[-20.0, -3.0, 0.0, 0.5, 7.9, 8.1, 60.0]], 200),
    "expit": (jsp.expit, [_REAL], 50),
    "logsumexp": (lambda x: jsp.logsumexp(x[:-3]), [_REAL], 50),
    "xlogy": (jsp.xlogy, [[0.0, 0.5, 3.0], [0.0, 0.5, 40.0]], 20),
    "entr": (jsp.entr, [[-1.0, 0.0, 0.3, 4.0]], 20),
    "sinc": (jnp.sinc, [[-2.5, -1.0, 0.0, 1e-4, 0.5, 3.0]], 100),
    "tan": (
        lambda x: jnp.tan(x),
        [[-9.0, -1.57, -0.2, 0.0, 0.7, 1.57, 4.7, 30.0]],
        5000,
    ),
    "acos": (lambda x: jnp.acos(x), [[-1.0, -0.99, *_UNIT, 1.5]], 50),
    "asin": (lambda x: jnp.asin(x), [[-1.0, -0.99, *_UNIT, 1.5]], 50),
    "atan": (lambda x: jnp.atan(x), [_REAL], 50),
    "acosh": (
        lambda x: jnp.acosh(x),
        [[-1e30, -1.0, 0.5, 1.0, 1.0001, 1.5, 30.0, 1e6]],
        5000,
    ),
    "asinh": (lambda x: jnp.asinh(x), [_REAL], 50),
    "atanh": (
        lambda x: jnp.atanh(x),
        [[-1.0, -0.99, -1e-4, 0.0, 0.3, 1.0, 2.0]],
        100,
    ),
    "cbrt": (jnp.cbrt, [_REAL], 50),
}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", list(_FUNCTIONS))
def test_function_matches_jax(name: str, dtype: Any) -> None:
    function, values, units = _FUNCTIONS[name]
    grid = np.array(list(itertools.product(*values)), dtype)
    precision = np.finfo(dtype)
    # JAX rounds subnormal numbers to zero. Near the zeros of these functions, only
    # the absolute error is small.
    zeros = name in ("gammaln", "betaln", "digamma", "gammaincc", "expit", "sinc")
    atol = 32 * precision.eps if zeros else precision.tiny
    with jax.enable_x64(dtype == np.float64):
        assert_matches_jax(
            function, *grid.T, rtol=units * float(precision.eps), atol=float(atol)
        )


def test_float64_tangent_near_its_poles_and_zeros() -> None:
    """The sine of ONNX Runtime has a large relative error near multiples of pi."""
    turns = np.arange(-40, 41) * np.pi / 2
    x = np.concatenate([turns + shift for shift in (0.0, 1e-9, -1e-4, 0.3)])
    with jax.enable_x64(True):
        assert_matches_jax(lambda x: jnp.tan(x), x, rtol=1e-14, atol=0.0)


def test_zeta_of_a_batch_and_a_fixed_value() -> None:
    x = np.array([[1.5, 2.0, 9.0], [3.0, 4.5, 6.0]], np.float32)
    q = np.array([0.5], np.float32)
    function = jax.vmap(jax.scipy.special.zeta, in_axes=(0, None))
    assert_matches_jax(lambda x, q: function(x, q), x, q, rtol=1e-5)
