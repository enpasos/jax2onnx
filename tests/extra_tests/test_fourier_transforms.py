# tests/extra_tests/test_fourier_transforms.py

"""Discrete Fourier transforms agree with JAX."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax, op_types

_RNG: np.random.Generator = np.random.default_rng(0)
_REAL: np.ndarray = _RNG.normal(size=(3, 8)).astype(np.float32)
_COMPLEX: np.ndarray = (_REAL + 1j * _RNG.normal(size=(3, 8))).astype(np.complex64)
_ATOL: float = 2e-5

_TRANSFORMS: dict[str, Callable[..., Any]] = {
    "fft": lambda x: jnp.fft.fft(x),
    "ifft": lambda x: jnp.fft.ifft(x),
    "fft of axis 0": lambda x: jnp.fft.fft(x, axis=0),
    "fft2": lambda x: jnp.fft.fft2(x),
    "ifft2": lambda x: jnp.fft.ifft2(x),
    "fftn": lambda x: jnp.fft.fftn(x),
    "magnitude": lambda x: jnp.abs(jnp.fft.fft(x)),
    "power": lambda x: jnp.fft.fft(x).real ** 2 + jnp.fft.fft(x).imag ** 2,
    "back and forth": lambda x: jnp.fft.ifft(jnp.fft.fft(x)).real,
}
_REAL_TRANSFORMS: dict[str, Callable[..., Any]] = {
    "fft of one axis": lambda x: jnp.fft.fft(x[0]),
    "shorter fft": lambda x: jnp.fft.fft(x, n=5),
    "longer fft": lambda x: jnp.fft.fft(x, n=12),
    "rfft": lambda x: jnp.fft.rfft(x),
    "rfft of axis 0": lambda x: jnp.fft.rfft(x, axis=0),
    "rfft2": lambda x: jnp.fft.rfft2(x),
    "irfft": lambda x: jnp.fft.irfft(jnp.fft.rfft(x)),
    "irfft2": lambda x: jnp.fft.irfft2(jnp.fft.rfft2(x)),
    "hfft": lambda x: jnp.fft.hfft(x),
    "magnitude of rfft": lambda x: jnp.abs(jnp.fft.rfft(x)),
    "shifted": lambda x: jnp.fft.fftshift(jnp.abs(jnp.fft.fft(x))),
    "convolution": lambda x: jnp.fft.irfft(jnp.fft.rfft(x) * jnp.fft.rfft(x[::-1])),
    "batch": lambda x: jax.vmap(jnp.fft.fft)(x),
}


@pytest.mark.parametrize("name", [*_TRANSFORMS, *_REAL_TRANSFORMS])
def test_real_input(name: str) -> None:
    function = {**_TRANSFORMS, **_REAL_TRANSFORMS}[name]
    model = assert_matches_jax(function, _REAL, atol=_ATOL)
    assert "DFT" in op_types(model)


@pytest.mark.parametrize("name", _TRANSFORMS)
def test_complex_input(name: str) -> None:
    assert_matches_jax(_TRANSFORMS[name], _COMPLEX, atol=_ATOL)


@pytest.mark.parametrize("name", ["fft", "ifft", "irfft", "magnitude", "rfft2"])
def test_symbolic_batch(name: str) -> None:
    function = {**_TRANSFORMS, **_REAL_TRANSFORMS}[name]
    image = _REAL.reshape(1, 3, 8)
    assert_matches_jax(function, image, specs=[("B", 3, 8)], atol=_ATOL)


@pytest.mark.parametrize("opset", [17, 19, 20])
@pytest.mark.parametrize("name", ["fft of one axis", "rfft2", "irfft"])
def test_axis_before_and_after_opset_20(name: str, opset: int) -> None:
    """The axis of ``DFT`` was an attribute and became an input."""
    assert_matches_jax(_REAL_TRANSFORMS[name], _REAL, atol=_ATOL, opset=opset)


@pytest.mark.parametrize("length", [1, 4, 5, 8])
@pytest.mark.parametrize("name", ["fft", "ifft", "fft2", "back and forth"])
def test_float64(name: str, length: int) -> None:
    """The result keeps the precision of float64 for every length."""
    with jax.enable_x64(True):
        x = np.asarray(_REAL, np.float64)[:, :length]
        assert_matches_jax(_TRANSFORMS[name], x, rtol=1e-13, atol=1e-13)


def test_float64_of_a_real_spectrum() -> None:
    with jax.enable_x64(True):
        x = np.asarray(_REAL, np.float64)
        assert_matches_jax(_REAL_TRANSFORMS["irfft"], x, rtol=1e-13, atol=1e-13)


def test_magnitude_of_extreme_numbers() -> None:
    values = [0, 3 + 4j, 1e30 - 1e30j, 1e-30 + 1e-30j, np.inf + 1j, complex(-np.inf)]
    x = np.array(values, np.complex64)
    assert_matches_jax(lambda x: jnp.abs(x), x)
    assert_matches_jax(lambda x: jax.lax.abs(x), x)
