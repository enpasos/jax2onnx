# tests/extra_tests/faithful/test_activation_parameters.py

"""The parameter of an activation can be learned, for example one per channel."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from flax import nnx

from tests.extra_tests.helpers.runtime import assert_matches_jax, op_types

_ACTIVATIONS: dict[str, tuple[Any, str]] = {
    f"{module.__name__}.{name}": (module, name)
    for module in (jax.nn, nnx, nn)
    for name in ("elu", "celu", "leaky_relu", "squareplus")
    if hasattr(module, name)
}


@pytest.mark.parametrize("shape", [(), (4,), (3, 1)])
@pytest.mark.parametrize("name", list(_ACTIVATIONS))
def test_learned_parameter(name: str, shape: tuple[int, ...]) -> None:
    module, function = _ACTIVATIONS[name]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 4)).astype(np.float32)
    parameter = np.asarray(rng.uniform(0.1, 1, shape), np.float32)
    assert_matches_jax(lambda x, a: getattr(module, function)(x, a), x, parameter)


@pytest.mark.parametrize("shape", [(4,), (3, 1), (2, 1, 4)], ids=str)
def test_learned_slope_of_equinox(shape: tuple[int, ...]) -> None:
    """The result has more axes than the input if the slope has more."""
    rng = np.random.default_rng(0)
    slope = jnp.asarray(rng.uniform(0.1, 1, shape), jnp.float32)
    assert_matches_jax(eqx.nn.PReLU(slope), rng.normal(size=(3, 4)).astype(np.float32))


@pytest.mark.parametrize("name", ["elu", "celu", "leaky_relu"])
def test_fixed_parameter_stays_an_attribute(name: str) -> None:
    x = np.linspace(-2, 2, 5, dtype=np.float32)
    model = assert_matches_jax(lambda x: getattr(jax.nn, name)(x, 0.3), x)
    assert {"elu": "Elu", "celu": "Celu", "leaky_relu": "LeakyRelu"}[name] in op_types(
        model
    )
