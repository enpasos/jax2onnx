# tests/extra_tests/faithful/test_paddings_of_unknown_size.py

"""Paddings of convolutions and windows, also when the image size is unknown."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
from flax import linen as nn
from flax import nnx
from flax.linen import pooling as linen_pooling
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
import onnx
import pytest

from jax2onnx import to_onnx
from tests.extra_tests.helpers.runtime import assert_matches_jax, run_onnx

_WINDOW = (3, 2)
Call = Callable[[jax.Array], jax.Array]


def _nnx(strides: int, dilation: int, padding: str) -> Call:
    return nnx.Conv(
        3,
        4,
        _WINDOW,
        strides=strides,
        kernel_dilation=dilation,
        padding=padding,
        rngs=nnx.Rngs(0),
    )


def _linen(strides: int, dilation: int, padding: str) -> Call:
    layer = nn.Conv(
        4, _WINDOW, strides=strides, kernel_dilation=dilation, padding=padding
    )
    parameters = layer.init(jax.random.key(0), jnp.zeros((1, 8, 8, 3)))
    return lambda x: layer.apply(parameters, x)


def _equinox(strides: int, dilation: int, padding: str) -> Call:
    layer = eqx.nn.Conv2d(
        3,
        4,
        _WINDOW,
        stride=strides,
        dilation=dilation,
        padding=padding,
        dtype=jnp.float32,
        key=jax.random.key(0),
    )
    return lambda x: jax.vmap(layer)(jnp.transpose(x, (0, 3, 1, 2)))


def _lax(strides: int, dilation: int, padding: str) -> Call:
    kernel = np.random.default_rng(1).normal(size=(*_WINDOW, 3, 4)).astype(np.float32)
    return lambda x: lax.conv_general_dilated(
        x,
        kernel.astype(x.dtype),
        (strides, strides),
        padding,
        rhs_dilation=(dilation, dilation),
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )


def _window(
    start: float, combine: Callable[..., Any]
) -> Callable[[int, int, str], Call]:
    def build(strides: int, dilation: int, padding: str) -> Call:
        return lambda x: lax.reduce_window(
            x,
            jnp.asarray(start, x.dtype),
            combine,
            (1, *_WINDOW, 1),
            (1, strides, strides, 1),
            padding,
            window_dilation=(1, dilation, dilation, 1),
        )

    return build


_BUILDERS: dict[str, Callable[[int, int, str], Call]] = {
    "nnx": _nnx,
    "linen": _linen,
    "equinox": _equinox,
    "lax": _lax,
    "maximum": _window(-np.inf, lax.max),
    "minimum": _window(np.inf, lax.min),
    "sum": _window(0.0, lax.add),
}


def _assert_same_for_all_sizes(function: Call, dtype: Any = np.float32) -> None:
    model: onnx.ModelProto | None = None
    for shape in ((1, 8, 8, 3), (2, 7, 9, 3), (1, 5, 6, 3)):
        x = np.random.default_rng(0).normal(size=shape).astype(dtype)
        if model is None:
            specs = [jax.ShapeDtypeStruct(("B", "H", "W", 3), dtype)]
            model = assert_matches_jax(function, x, specs=specs, rtol=1e-4, atol=1e-5)
        (actual,) = run_onnx(model, [x])
        np.testing.assert_allclose(
            actual, function(jnp.asarray(x)), rtol=1e-4, atol=1e-5, strict=True
        )


@pytest.mark.parametrize("dilation", [1, 2])
@pytest.mark.parametrize("strides", [1, 2])
@pytest.mark.parametrize("name", list(_BUILDERS))
def test_same_padding(name: str, strides: int, dilation: int) -> None:
    _assert_same_for_all_sizes(_BUILDERS[name](strides, dilation, "SAME"))


@pytest.mark.parametrize("dilation", [1, 2])
@pytest.mark.parametrize("name", ["nnx", "linen", "lax", "maximum"])
def test_same_padding_with_more_at_the_start(name: str, dilation: int) -> None:
    _assert_same_for_all_sizes(_BUILDERS[name](2, dilation, "SAME_LOWER"))


@pytest.mark.parametrize("name", ["lax", "maximum", "sum"])
def test_same_padding_in_float64(name: str) -> None:
    with jax.enable_x64(True):
        _assert_same_for_all_sizes(_BUILDERS[name](2, 2, "SAME"), np.float64)


@pytest.mark.parametrize("size", [(6, 6), (7, 9), ("H", "W")], ids=str)
@pytest.mark.parametrize("window", [1, 2])
@pytest.mark.parametrize("pool", ["avg_pool", "max_pool", "min_pool"])
def test_windows_smaller_than_the_stride(
    pool: str, window: int, size: tuple[int | str, int | str]
) -> None:
    def fn(x: jax.Array) -> jax.Array:
        function = getattr(linen_pooling, pool)
        y: jax.Array = function(x, (window, window), strides=(4, 4), padding="SAME")
        return y

    if isinstance(size[0], str):
        _assert_same_for_all_sizes(fn)
        return
    x = np.random.default_rng(0).normal(size=(2, *size, 3)).astype(np.float32)
    model = assert_matches_jax(fn, x)
    # Not every runtime understands ``auto_pad`` in the same way.
    assert not any(a.name == "auto_pad" for n in model.graph.node for a in n.attribute)


@pytest.mark.parametrize("count_include_pad", [True, False])
@pytest.mark.parametrize("window, stride", [(2, 1), (3, 2), (4, 3)])
def test_averages_at_the_border(
    window: int, stride: int, count_include_pad: bool
) -> None:
    # The end gets more padding than the start. ONNX Runtime 1.24.1 divides there by too
    # few elements if the pool pads by itself.
    _assert_same_for_all_sizes(
        lambda x: nnx.avg_pool(
            x,
            (window, window),
            strides=(stride, stride),
            padding="SAME",
            count_include_pad=count_include_pad,
        )
    )


_EQUINOX_POOLS: dict[str, dict[str, Any]] = {
    "end": dict(kernel_size=3, stride=2, padding=((0, 1), (0, 1))),
    "as large as the window": dict(kernel_size=2, stride=1, padding=((2, 0), (1, 2))),
    "one element": dict(kernel_size=1, stride=2, padding=1),
    "ceil": dict(kernel_size=(3, 2), stride=2, use_ceil=True),
    "ceil and padding": dict(kernel_size=4, stride=3, padding=1, use_ceil=True),
}


@pytest.mark.parametrize("options", _EQUINOX_POOLS.values(), ids=_EQUINOX_POOLS.keys())
@pytest.mark.parametrize("pool", ["AvgPool2d", "MaxPool2d", "Pool"])
def test_equinox_pools(pool: str, options: dict[str, Any]) -> None:
    layer = (
        eqx.nn.Pool(-jnp.inf, lax.max, 2, **options)
        if pool == "Pool"
        else getattr(eqx.nn, pool)(**options)
    )
    _assert_same_for_all_sizes(
        lambda x: jax.vmap(layer)(jnp.transpose(x, (0, 3, 1, 2)))
    )


def test_equinox_pool_under_two_vmaps() -> None:
    layer = eqx.nn.AvgPool2d(2, 2, ((0, 1), (1, 0)))
    x = np.random.default_rng(0).normal(size=(2, 4, 3, 6, 5)).astype(np.float32)
    model = assert_matches_jax(lambda x: jax.vmap(jax.vmap(layer))(x), x)
    assert [n.op_type for n in model.graph.node].count("AveragePool") == 1


@pytest.mark.parametrize("pool", ["AvgPool2d", "MaxPool2d"])
def test_a_batch_of_equinox_needs_one_node(pool: str) -> None:
    layer = getattr(eqx.nn, pool)(2, 2)
    model = to_onnx(jax.vmap(layer), inputs=[(2, 3, 6, 5)])
    operator = {"AvgPool2d": "AveragePool", "MaxPool2d": "MaxPool"}[pool]
    assert [node.op_type for node in model.graph.node] == [operator]


def test_padding_that_equinox_rejects() -> None:
    layer = eqx.nn.MaxPool2d(2, 3, use_ceil=True)
    x = np.zeros((3, 6, 7), np.float32)
    with pytest.raises(RuntimeError, match="Padding"):
        layer(jnp.asarray(x))
    with pytest.raises(RuntimeError, match="Padding"):
        to_onnx(layer, inputs=[x.shape])


def _pool_and_number_rows(x: jax.Array) -> jax.Array:
    y = nn.pool(x, 0.0, lax.add, (3, 2), (2, 2), "SAME")
    return y + jnp.arange(y.shape[1], dtype=y.dtype)[:, None, None]


def _mean_without_padding(x: jax.Array) -> jax.Array:
    # ``avg_pool`` of Flax with ``count_include_pad=False``, in the same order.
    total = nn.pool(x, 0.0, lax.add, (3, 2), (2, 2), "SAME")
    ones = jnp.ones((1, *x.shape[1:-1], 1), x.dtype)
    return total / nn.pool(ones, 0.0, lax.add, (3, 2), (2, 2), "SAME")


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: nn.pool(x, 0.0, lax.add, (3, 2), (2, 2), "SAME"),
        lambda x: nn.pool(x, -jnp.inf, lax.max, (3, 2), (2, 2), ((1, 1), (0, 1))),
        lambda x: nn.pool(x, np.float32(1), lax.max, (3, 2), (2, 2), "VALID"),
        _pool_and_number_rows,
        _mean_without_padding,
    ],
    ids=["sum", "explicit", "start", "size of the result", "mean"],
)
def test_generic_flax_pool(fn: Call) -> None:
    _assert_same_for_all_sizes(fn)


def _rows_to_an_even_number(x: jax.Array) -> tuple[tuple[int, int], tuple[int, int]]:
    return (0, x.shape[1] % 2), (0, 1)


@pytest.mark.parametrize("pool", ["avg_pool", "max_pool"])
def test_padding_calculated_from_the_size(pool: str) -> None:
    _assert_same_for_all_sizes(
        lambda x: getattr(nn, pool)(x, (2, 2), (2, 2), _rows_to_an_even_number(x))
    )


@pytest.mark.parametrize("name", ["strides", "explicit", "beyond"])
def test_transposed_linen_convolution(name: str) -> None:
    options: dict[str, Any] = {
        # The stride exceeds the kernel, so the result has rows without any input.
        "strides": dict(strides=(4, 3)),
        "explicit": dict(padding=((1, 2), (0, 1))),
        "beyond": dict(strides=(2, 2), padding=((3, 4), (2, 0))),
    }[name]
    layer = nn.ConvTranspose(4, _WINDOW, bias_init=nn.initializers.ones, **options)
    parameters = layer.init(jax.random.key(0), jnp.zeros((1, 8, 8, 3)))
    _assert_same_for_all_sizes(lambda x: layer.apply(parameters, x))


@pytest.mark.parametrize("layer", ["nnx", "linen", "equinox"])
def test_dilated_layers_with_a_known_size(layer: str) -> None:
    x = np.random.default_rng(0).normal(size=(1, 7, 9, 3)).astype(np.float32)
    assert_matches_jax(_BUILDERS[layer](2, 2, "SAME"), x, rtol=1e-4, atol=1e-5)
