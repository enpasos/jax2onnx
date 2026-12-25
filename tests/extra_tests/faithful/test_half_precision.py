# tests/extra_tests/faithful/test_half_precision.py

"""Functions that decide by the kind of a type also know bfloat16.

ONNX Runtime has no bfloat16 kernels for the CPU, so the evaluator of ONNX runs
the models.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from flax import linen as nn
from flax import nnx
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
from onnx.reference import ReferenceEvaluator
import pytest

from jax2onnx import to_onnx
from tests.extra_tests.helpers.runtime import assert_matches_jax

_X = np.array([[1.5, -2.0, np.nan], [7.0, 0.5, -3.25]], np.float32)
_Y = np.array([[0.5, 0.75, 2.0], [-2.0, 0.3, 1.5]], np.float32)


@pytest.mark.parametrize(
    "function",
    [
        lambda x, y: jnp.floor_divide(x, y),
        lambda x, y: 0.5 // y,
        lambda x, y: lax.rem(x, y),
        lambda x, y: jnp.fmod(x, y),
        lambda x, y: jnp.mod(x, y),
        lambda x, y: jnp.divmod(x, y)[0],
        lambda x, y: jnp.nancumprod(x, axis=1),
        lambda x, y: jnp.sort(x, axis=1),
        lambda x, y: jnp.clip(x, -1, 1),
        lambda x, y: lax.reduce_precision(x, 5, 3),
    ],
)
def test_bfloat16_matches_jax(function: Callable[..., jax.Array]) -> None:
    def program(x: jax.Array, y: jax.Array) -> jax.Array:
        result = function(x.astype(jnp.bfloat16), y.astype(jnp.bfloat16))
        assert result.dtype == jnp.bfloat16
        return result.astype(jnp.float32)

    model = to_onnx(program, [_X.shape, _Y.shape])
    inputs = {value.name: x for value, x in zip(model.graph.input, (_X, _Y))}
    (actual,) = ReferenceEvaluator(model).run(None, inputs)
    np.testing.assert_array_equal(actual, program(jnp.asarray(_X), jnp.asarray(_Y)))


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("library", [nn, nnx])
def test_mean_without_padding_has_the_type_of_flax(
    library: Any, dtype: Any, x64: bool
) -> None:
    # Flax divides the sums by counts in the default type of JAX.
    x = np.random.default_rng(0).normal(size=(1, 5, 5, 2)).astype(dtype)
    with jax.enable_x64(x64):
        assert_matches_jax(
            lambda x: library.avg_pool(
                x, (3, 3), (1, 1), "SAME", count_include_pad=False
            ),
            x,
            atol=2e-3 if dtype == np.float16 else 1e-6,
        )
