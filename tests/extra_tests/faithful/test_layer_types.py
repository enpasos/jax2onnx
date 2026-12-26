# tests/extra_tests/faithful/test_layer_types.py

"""Layers whose input, parameters and calculation have different types.

A model in half precision often keeps its parameters in single precision, and a
layer without a type of its own calculates in the wider of the given types.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
from flax import linen as nn, nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax

_LINEN: dict[str, Callable[..., nn.Module]] = {
    "dense": lambda **types: nn.Dense(3, **types),
    "dense_general": lambda **types: nn.DenseGeneral((2, 3), axis=(-2, -1), **types),
    "einsum": lambda **types: nn.Einsum((4, 5), "abc,cd->abd", **types),
    "conv": lambda **types: nn.Conv(2, (2,), **types),
    "layer_norm": lambda **types: nn.LayerNorm(**types),
    "layer_norm_of_two_axes": lambda **types: nn.LayerNorm(
        reduction_axes=(-2, -1), feature_axes=(-2, -1), **types
    ),
    "rms_norm": lambda **types: nn.RMSNorm(**types),
    "group_norm": lambda **types: nn.GroupNorm(2, **types),
    "spectral_norm": lambda **types: nn.SpectralNorm(nn.Dense(3, **types)),
    "weight_norm": lambda **types: nn.WeightNorm(nn.Dense(3, **types)),
    "attention": lambda **types: nn.MultiHeadDotProductAttention(2, **types),
}
_NNX: dict[str, Callable[..., nnx.Module]] = {
    "linear": lambda **types: nnx.Linear(4, 3, **types),
    "linear_general": lambda **types: nnx.LinearGeneral(
        (3, 4), (2, 3), axis=(-2, -1), **types
    ),
    "einsum": lambda **types: nnx.Einsum("abc,cd->abd", (4, 5), (5,), **types),
    "conv": lambda **types: nnx.Conv(4, 2, (2,), **types),
    "layer_norm": lambda **types: nnx.LayerNorm(4, **types),
    "rms_norm": lambda **types: nnx.RMSNorm(4, **types),
    "group_norm": lambda **types: nnx.GroupNorm(4, 2, **types),
    "attention": lambda **types: nnx.MultiHeadAttention(2, 4, decode=False, **types),
    "prelu": lambda rngs, **types: nnx.PReLU(0.2, **types),
}
_KEY: Any = np.zeros(2, np.uint32)
_EQUINOX: dict[str, Callable[..., Any]] = {
    "linear": lambda dtype: jax.vmap(
        jax.vmap(eqx.nn.Linear(4, 3, dtype=dtype, key=_KEY))
    ),
    "linear_without_bias": lambda dtype: jax.vmap(
        jax.vmap(eqx.nn.Linear(4, 3, use_bias=False, dtype=dtype, key=_KEY))
    ),
    "layer_norm": lambda dtype: jax.vmap(jax.vmap(eqx.nn.LayerNorm(4, dtype=dtype))),
    "rms_norm": lambda dtype: jax.vmap(jax.vmap(eqx.nn.RMSNorm(4, dtype=dtype))),
    "group_norm": lambda dtype: jax.vmap(eqx.nn.GroupNorm(1, 3, dtype=dtype)),
    "attention": lambda dtype: _attention(dtype),
    "gru_cell": lambda dtype: jax.vmap(jax.vmap(_gru_cell(dtype))),
    "prelu": lambda dtype: eqx.nn.PReLU(jnp.asarray(0.2, dtype)),
}


def _attention(dtype: Any) -> Callable[[jax.Array], jax.Array]:
    layer = eqx.nn.MultiheadAttention(2, 4, dtype=dtype, key=_KEY)
    return jax.vmap(lambda x: layer(x, x, x))


def _gru_cell(dtype: Any) -> Callable[[jax.Array], jax.Array]:
    cell = eqx.nn.GRUCell(4, 3, dtype=dtype, key=_KEY)
    return lambda x: cell(x, jnp.zeros(3, x.dtype))


def _input(dtype: str) -> np.ndarray[Any, Any]:
    values = np.random.default_rng(0).normal(size=(2, 3, 4))
    return values.astype(dtype)


def _tolerances(*dtypes: Any) -> dict[str, float]:
    """The narrowest type decides how much the order of the rounding matters."""
    epsilon = max(float(jnp.finfo(dtype).eps) for dtype in dtypes if dtype)
    return {"rtol": 20 * epsilon, "atol": 20 * epsilon}


# The types of the input, of the parameters and of the calculation
_FLAX_TYPES: list[tuple[str, str, str | None]] = [
    ("float16", "float32", None),
    ("float32", "float16", None),
    ("float16", "float32", "float16"),
    ("float32", "float32", "float16"),
    ("float16", "float16", "float32"),
]


@pytest.mark.parametrize("types", _FLAX_TYPES, ids=str)
@pytest.mark.parametrize("name", list(_LINEN))
def test_linen(name: str, types: tuple[str, str, str | None]) -> None:
    given, parameters, calculation = types
    x = _input(given)
    layer = _LINEN[name](param_dtype=parameters, dtype=calculation)
    options = {"update_stats": False} if name == "spectral_norm" else {}
    variables = layer.init(jax.random.key(0), jnp.asarray(x), **options)
    assert_matches_jax(
        lambda x: layer.apply(variables, x, **options), x, **_tolerances(*types)
    )


@pytest.mark.parametrize("types", _FLAX_TYPES, ids=str)
@pytest.mark.parametrize("name", list(_NNX))
def test_nnx(name: str, types: tuple[str, str, str | None]) -> None:
    given, parameters, calculation = types
    layer = _NNX[name](param_dtype=parameters, dtype=calculation, rngs=nnx.Rngs(0))
    assert_matches_jax(layer, _input(given), **_tolerances(*types))


@pytest.mark.parametrize(
    "types", [("float16", "float32"), ("float32", "float16")], ids=str
)
@pytest.mark.parametrize("name", list(_EQUINOX))
def test_equinox(name: str, types: tuple[str, str]) -> None:
    given, parameters = types
    assert_matches_jax(_EQUINOX[name](parameters), _input(given), **_tolerances(*types))


def test_equinox_layer_with_integers() -> None:
    layer = eqx.nn.Linear(4, 3, key=_KEY)
    assert_matches_jax(layer, np.arange(4, dtype=np.int32))


def test_layer_norm_of_a_half_precision_model_converts_twice() -> None:
    """Flax normalizes in single precision and rounds only the result."""
    norm = nn.LayerNorm(dtype=jnp.float16)
    x = _input("float16")
    variables = norm.init(jax.random.key(0), jnp.asarray(x))
    model = assert_matches_jax(
        lambda x: norm.apply(variables, x), x, **_tolerances("float16")
    )
    operators = [node.op_type for node in model.graph.node]
    assert operators[0] == operators[-1] == "Cast"
    assert operators.count("Cast") == 2
