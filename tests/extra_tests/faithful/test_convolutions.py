# tests/extra_tests/faithful/test_convolutions.py

"""Convolutions and window sums that have no ONNX operator or no kernel."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
from flax import linen as nn
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax, op_types

_NHWC = ("NHWC", "HWIO", "NHWC")
_NCHW = ("NCHW", "OIHW", "NCHW")

# Shapes of the operands and the arguments of ``lax.conv_general_dilated``.
_CONVOLUTIONS: dict[str, tuple[tuple[int, ...], tuple[int, ...], dict[str, Any]]] = {
    "1d": ((2, 3, 9), (4, 3, 3), dict(window_strides=(2,), padding=((1, 2),))),
    "2d": (
        (2, 7, 8, 3),
        (3, 2, 3, 5),
        dict(
            window_strides=(1, 2),
            padding=((1, 1), (0, 1)),
            rhs_dilation=(2, 1),
            dimension_numbers=_NHWC,
        ),
    ),
    "3d": (
        (2, 5, 6, 4, 3),
        (2, 3, 1, 3, 4),
        dict(
            window_strides=(1, 2, 1),
            padding="SAME",
            dimension_numbers=("NDHWC", "DHWIO", "NDHWC"),
        ),
    ),
    "feature_groups": (
        (2, 4, 7, 7),
        (6, 2, 3, 3),
        dict(
            window_strides=(1, 1),
            padding="SAME",
            feature_group_count=2,
            dimension_numbers=_NCHW,
        ),
    ),
    "batch_groups": (
        (4, 3, 6, 5),
        (6, 3, 2, 3),
        dict(window_strides=(1, 1), padding="VALID", batch_group_count=2),
    ),
    "input_dilation": (
        (2, 3, 4, 5),
        (4, 3, 3, 3),
        dict(window_strides=(1, 1), padding=((1, 1), (2, 1)), lhs_dilation=(2, 3)),
    ),
    "input_dilation_with_strides": (
        (2, 3, 4, 5),
        (4, 3, 3, 3),
        dict(window_strides=(2, 3), padding=((1, 1), (2, 1)), lhs_dilation=(3, 2)),
    ),
    "negative_padding": (
        (2, 3, 7, 6),
        (4, 3, 2, 2),
        dict(window_strides=(1, 1), padding=((-1, 0), (1, -2))),
    ),
}


def _array(shape: tuple[int, ...], dtype: Any, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed)
    if np.issubdtype(dtype, np.integer):
        return generator.integers(-9, 10, shape).astype(dtype)
    values = generator.normal(size=shape)
    if np.issubdtype(dtype, np.complexfloating):
        values = values + 1j * generator.normal(size=shape)
    return values.astype(dtype)


@pytest.mark.parametrize(
    "dtype",
    [np.float32, np.float64, np.int32, np.complex64, np.complex128],
    ids=lambda dtype: np.dtype(dtype).name,
)
@pytest.mark.parametrize("case", list(_CONVOLUTIONS))
def test_convolutions_match_jax(case: str, dtype: Any) -> None:
    lhs_shape, rhs_shape, arguments = _CONVOLUTIONS[case]
    with jax.enable_x64():
        assert_matches_jax(
            lambda x, kernel: jax.lax.conv_general_dilated(x, kernel, **arguments),
            _array(lhs_shape, dtype, 0),
            _array(rhs_shape, dtype, 1),
        )


@pytest.mark.parametrize("size", [6, 11])
def test_float64_convolution_accepts_symbolic_sizes(size: int) -> None:
    with jax.enable_x64():
        kernel = jnp.asarray(_array((3, 2, 3, 5), np.float64, 1))
        assert_matches_jax(
            lambda x: jax.lax.conv_general_dilated(
                x, kernel, (2, 1), ((1, 1), (0, 1)), dimension_numbers=_NHWC
            ),
            _array((size - 4, size, 6, 3), np.float64, 0),
            specs=[jax.ShapeDtypeStruct(("B", "H", 6, 3), np.float64)],
        )


def test_large_windows_compute_their_indices() -> None:
    """The index table of a long signal is not stored in the model."""
    with jax.enable_x64():
        model = assert_matches_jax(
            lambda x, kernel: jax.lax.conv_general_dilated(x, kernel, (1,), "SAME"),
            _array((1, 1, 1_000), np.float64, 0),
            _array((1, 1, 15), np.float64, 1),
            rtol=1e-11,
            atol=1e-11,
        )
    assert "Range" in op_types(model)
    assert max(np.prod(tensor.dims) for tensor in model.graph.initializer) < 1_000


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int32])
def test_window_sums_match_jax(dtype: Any) -> None:
    arguments = dict(
        window_dimensions=(1, 3, 2),
        window_strides=(1, 2, 1),
        padding=((0, 0), (1, 1), (0, 2)),
        window_dilation=(1, 1, 2),
    )
    with jax.enable_x64():
        assert_matches_jax(
            lambda x: jax.lax.reduce_window(
                x, jnp.zeros((), x.dtype), jax.lax.add, **arguments
            ),
            _array((2, 7, 6), dtype, 0),
        )


_KEY = jax.random.key(0)
# Constructors of layers, with the shape of an input.
_LAYERS: dict[str, tuple[Callable[[], Any], tuple[int, ...]]] = {
    "nnx.Conv": (
        lambda: nnx.Conv(
            3, 4, (3, 3), strides=2, param_dtype=jnp.float64, rngs=nnx.Rngs(0)
        ),
        (2, 7, 8, 3),
    ),
    "nnx.ConvTranspose": (
        lambda: nnx.ConvTranspose(
            3, 4, (3, 3), strides=2, param_dtype=jnp.float64, rngs=nnx.Rngs(0)
        ),
        (2, 5, 4, 3),
    ),
    "nnx.avg_pool": (
        lambda: lambda x: nnx.avg_pool(x, (2, 2), strides=(2, 1)),
        (2, 6, 7, 3),
    ),
    "linen.avg_pool": (
        lambda: lambda x: nn.avg_pool(x, (3, 2), padding="SAME"),
        (2, 6, 7, 3),
    ),
    "linen.Conv": (
        lambda: _linen(nn.Conv(4, (3, 3), param_dtype=jnp.float64), (2, 7, 8, 3)),
        (2, 7, 8, 3),
    ),
    "linen.ConvTranspose": (
        lambda: _linen(
            nn.ConvTranspose(4, (3, 3), strides=(2, 2), param_dtype=jnp.float64),
            (2, 5, 4, 3),
        ),
        (2, 5, 4, 3),
    ),
    "linen.ConvLocal": (
        lambda: _linen(nn.ConvLocal(4, (3,), param_dtype=jnp.float64), (2, 7, 3)),
        (2, 7, 3),
    ),
    "eqx.Conv2d": (
        lambda: eqx.nn.Conv2d(3, 4, 3, padding=1, dtype=jnp.float64, key=_KEY),
        (3, 7, 8),
    ),
    "eqx.ConvTranspose2d": (
        lambda: eqx.nn.ConvTranspose2d(3, 4, 3, 2, dtype=jnp.float64, key=_KEY),
        (3, 5, 4),
    ),
    "eqx.AvgPool2d": (lambda: eqx.nn.AvgPool2d(2, 2), (3, 6, 8)),
    "eqx.AdaptiveAvgPool2d": (lambda: eqx.nn.AdaptiveAvgPool2d((2, 3)), (3, 7, 9)),
}


def _linen(module: nn.Module, shape: tuple[int, ...]) -> Callable[..., Any]:
    variables = module.init(_KEY, jnp.zeros(shape, jnp.float64))
    return lambda x: module.apply(variables, x)


@pytest.mark.parametrize("name", list(_LAYERS))
def test_layers_compute_in_float64(name: str) -> None:
    build, shape = _LAYERS[name]
    with jax.enable_x64():
        assert_matches_jax(build(), _array(shape, np.float64, 0))
