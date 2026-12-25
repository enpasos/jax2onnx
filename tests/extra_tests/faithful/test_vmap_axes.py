# tests/extra_tests/faithful/test_vmap_axes.py

"""``jax.vmap`` maps every axis of a function or a layer to the right axis.

A plugin with its own batching rule has to shift the axes of the sample. The
rules are compared with JAX directly, which takes a few milliseconds per case
instead of an export.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx.converter.conversion_api import _activate_plugin_worlds
from tests.extra_tests.helpers.runtime import assert_matches_jax

_Function = Callable[..., Any]
_REDUCTIONS = "sum prod mean max min amax amin any all var std".split()
_INDEX_REDUCTIONS = ["argmax", "argmin"]
_OTHER_NUMPY = "sort argsort cumsum cumprod nancumprod flip median".split()


def _call(namespace: Any, name: str, *args: Any, **options: Any) -> _Function:
    """Look the function up when it is called, so that the plugin is used."""
    return lambda x: getattr(namespace, name)(x, *args, **options)


def _with_any_axes(axis: int | tuple[int, ...]) -> dict[str, _Function]:
    functions = {name: _call(jnp, name, axis=axis) for name in _REDUCTIONS}
    for name in _REDUCTIONS:
        functions[f"{name}, keepdims"] = _call(jnp, name, axis=axis, keepdims=True)
    for name in "softmax log_softmax logsumexp standardize".split():
        functions[name] = _call(jax.nn, name, axis=axis)
    for order in (None, 1, np.inf):
        functions[f"norm {order}"] = lambda x, order=order: jnp.linalg.norm(
            x, ord=order, axis=axis
        )
    return functions


def _with_one_axis(axis: int) -> dict[str, _Function]:
    functions = _with_any_axes(axis)
    for name in _INDEX_REDUCTIONS + _OTHER_NUMPY:
        functions[name] = _call(jnp, name, axis=axis)
    for name in _INDEX_REDUCTIONS:
        functions[f"{name}, keepdims"] = _call(jnp, name, axis=axis, keepdims=True)
    return functions | {
        "take": lambda x: jnp.take(x, np.array([[0, 2], [1, 1]]), axis=axis),
        "take one": lambda x: jnp.take(x, 1, axis=axis),
        "concatenate": lambda x: jnp.concatenate([x, 2 * x], axis=axis),
        "stack": lambda x: jnp.stack([x, 2 * x], axis=axis),
        "split": lambda x: jnp.split(x, [1, 2], axis=axis),
        "unstack": lambda x: jnp.unstack(x, axis=axis),
        "repeat": lambda x: jnp.repeat(x, 2, axis=axis),
        "moveaxis from": lambda x: jnp.moveaxis(x, axis, 0),
        "moveaxis to": lambda x: jnp.moveaxis(x, 0, axis),
        "squeeze": lambda x: jnp.squeeze(
            jnp.sum(x, axis=axis, keepdims=True), axis=axis
        ),
        "glu": lambda x: jax.nn.glu(jnp.concatenate([x, x + 1], axis), axis=axis),
        "one_hot": lambda x: jax.nn.one_hot((x > 0).astype(int), 6, axis=axis),
        "linspace": lambda x: jnp.linspace(x, x + 1, 6, axis=axis),
        "diagonal": lambda x: jnp.diagonal(x, 1, axis, (axis + 1) % 3),
    }


_CASES: dict[str, _Function] = {
    f"{name}, axis {axis}": function
    for axis in range(-3, 3)
    for name, function in _with_one_axis(axis).items()
} | {
    f"{name}, axes {axes}": function
    for axes in ((0, 1), (-1, 0), (-2, -1))
    for name, function in _with_any_axes(axes).items()
}


_LAYERS: dict[str, tuple[Callable[[jax.Array], _Function], tuple[int, ...]]] = {
    "Linear": (lambda key: eqx.nn.Linear(4, 5, key=key), (4,)),
    "Linear from a scalar": (lambda key: eqx.nn.Linear("scalar", 5, key=key), ()),
    "Linear to a scalar": (lambda key: eqx.nn.Linear(4, "scalar", key=key), (4,)),
    "Conv2d": (lambda key: eqx.nn.Conv2d(3, 4, 2, key=key), (3, 5, 4)),
    "AvgPool2d": (lambda key: eqx.nn.AvgPool2d(2, 2), (3, 5, 4)),
    "MaxPool1d": (lambda key: eqx.nn.MaxPool1d(2, 2), (3, 6)),
    "AdaptiveAvgPool2d": (lambda key: eqx.nn.AdaptiveAvgPool2d((3, 2)), (3, 7, 6)),
    "LayerNorm": (lambda key: eqx.nn.LayerNorm((3, 4)), (3, 4)),
    "GroupNorm": (lambda key: eqx.nn.GroupNorm(2, 4), (4, 5, 3)),
    "RMSNorm": (lambda key: eqx.nn.RMSNorm(4), (4,)),
    "RotaryPositionalEmbedding": (
        lambda key: eqx.nn.RotaryPositionalEmbedding(8, 5),
        (5, 8),
    ),
    "MultiheadAttention": (
        lambda key: lambda x: eqx.nn.MultiheadAttention(2, 8, key=key)(x, x, x),
        (5, 8),
    ),
}


def _check(function: _Function, shape: tuple[int, ...]) -> None:
    """Map ``function`` over the first and the last axis of an array."""
    mapped = jax.vmap(jax.vmap(function), in_axes=-1)
    x = jnp.asarray(
        np.random.default_rng(0).normal(size=(2, *shape, 3)), dtype=jnp.float32
    )
    expected = jax.tree.leaves(mapped(x))
    with _activate_plugin_worlds():
        closed = jax.make_jaxpr(mapped)(x)
    actual = jax.core.eval_jaxpr(closed.jaxpr, closed.consts, x)
    for got, want, promised in zip(actual, expected, closed.out_avals, strict=True):
        assert promised.shape == got.shape == want.shape
        assert promised.dtype == got.dtype == want.dtype
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", list(_CASES))
def test_axis_of_a_mapped_function(name: str) -> None:
    _check(_CASES[name], (3, 4, 5))


@pytest.mark.parametrize("name", list(_LAYERS))
def test_mapped_layer(name: str) -> None:
    make_layer, shape = _LAYERS[name]
    _check(make_layer(jax.random.PRNGKey(0)), shape)


@pytest.mark.parametrize("sizes", [("scalar", 3), (3, "scalar"), ("scalar", "scalar")])
def test_linear_layer_without_a_feature_axis(sizes: tuple[Any, Any]) -> None:
    layer = eqx.nn.Linear(*sizes, key=jax.random.PRNGKey(0))
    x = np.ones(() if sizes[0] == "scalar" else (3,), np.float32)
    assert_matches_jax(layer, x)
    assert_matches_jax(jax.vmap(layer), np.stack([x, 2 * x]))
