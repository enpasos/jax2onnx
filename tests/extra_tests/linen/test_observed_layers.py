# tests/extra_tests/linen/test_observed_layers.py

"""Programs that record or replace what the layers of Flax Linen return."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any

from flax import linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx import onnx_function
from tests.extra_tests.helpers.runtime import assert_matches_jax, model_nodes

_X = np.random.default_rng(0).normal(size=(2, 3, 4)).astype(np.float32)


class _Net(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        x = nn.LayerNorm()(x + nn.MultiHeadDotProductAttention(2, name="attention")(x))
        x = nn.Dropout(0.5, deterministic=True)(nn.gelu(nn.Dense(6, name="up")(x)))
        x = nn.BatchNorm(use_running_average=True)(nn.WeightNorm(nn.Dense(5))(x))
        return nn.Dense(4, name="down")(x)


@onnx_function
class _FunctionNet(_Net):
    pass


def _doubled(method: Callable[..., Any], args: Any, kwargs: Any, context: Any) -> Any:
    result = method(*args, **kwargs)
    return 2 * result if context.method_name == "__call__" else result


def _operators(model: Any) -> Counter[str]:
    return Counter(node.op_type for node in model_nodes(model))


@pytest.fixture(scope="module")
def variables() -> Mapping[str, Any]:
    return _Net().init(jax.random.key(0), jnp.asarray(_X))


@pytest.mark.parametrize("net", [_Net, _FunctionNet])
def test_interceptors_run_for_every_layer(
    net: type[nn.Module], variables: Mapping[str, Any]
) -> None:
    def program(x: jax.Array) -> jax.Array:
        with nn.intercept_methods(_doubled):
            return net().apply(variables, x)

    assert_matches_jax(program, _X, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("layers", [True, (nn.Dense, nn.LayerNorm)])
def test_results_of_every_layer_can_be_recorded(
    layers: Any, variables: Mapping[str, Any]
) -> None:
    wanted = layers if layers is True else lambda layer, _: isinstance(layer, layers)

    def program(x: jax.Array) -> Any:
        return _Net().apply(
            variables, x, capture_intermediates=wanted, mutable=["intermediates"]
        )

    model = assert_matches_jax(program, _X, rtol=1e-4, atol=1e-4)
    names = [value.name for value in model.graph.output]
    assert "out_1.intermediates.up.__call__.0" in names
    assert ("out_1.intermediates.attention.query.__call__.0" in names) == (
        layers is True
    )


def test_recorded_layers_need_no_other_operators() -> None:
    net = nn.Sequential([nn.LayerNorm(), nn.Dense(6), nn.relu, nn.Dense(4)])
    variables = net.init(jax.random.key(0), jnp.asarray(_X))

    def recorded(x: jax.Array) -> Any:
        return net.apply(variables, x, capture_intermediates=True, mutable=True)

    plain = _operators(assert_matches_jax(lambda x: net.apply(variables, x), _X))
    assert set(_operators(assert_matches_jax(recorded, _X)) - plain) <= {"Identity"}
