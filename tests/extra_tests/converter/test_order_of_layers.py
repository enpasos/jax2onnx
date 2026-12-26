# tests/extra_tests/converter/test_order_of_layers.py

"""A model calls the layers in a dictionary in the order of the JAX program.

JAX sorts the keys when it takes a pytree apart and builds it again.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Callable, Mapping
from typing import Any

import equinox as eqx
from flax import nnx
from flax.core import FrozenDict
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import onnxruntime as ort  # type: ignore[import-untyped]
import pytest

from jax2onnx import StateInput, onnx_function, to_onnx

_X = np.arange(12, dtype=np.float32).reshape(3, 4) / 12
_NAMES = ("second", "first", "last")
_Weights = Mapping[str, Any]


def _weights() -> dict[str, jax.Array]:
    values = np.random.default_rng(0).normal(size=(len(_NAMES), 4, 4))
    return dict(zip(_NAMES, jnp.asarray(values, jnp.float32)))


def _layers(weights: _Weights, x: jax.Array) -> jax.Array:
    for weight in weights.values():
        x = jnp.tanh(x @ weight)
    return x


class _FlaxModel(nnx.Module):
    def __init__(self, call: Callable[..., Any] = lambda layer, x: layer(x)) -> None:
        layers = (nnx.Linear(4, 4, rngs=nnx.Rngs(seed)) for seed in range(len(_NAMES)))
        self.layers = nnx.Dict(zip(_NAMES, layers))
        self.call = call

    def __call__(self, x: jax.Array) -> jax.Array:
        for layer in self.layers.values():
            x = jnp.tanh(self.call(layer, x))
        return x


class _EquinoxModel(eqx.Module):
    weights: dict[str, jax.Array]

    def __call__(self, x: jax.Array) -> jax.Array:
        return _layers(self.weights, x)


def _is_equal(
    function: Callable[..., Any], model: onnx.ModelProto, inputs: list[Any]
) -> bool:
    session = ort.InferenceSession(model.SerializeToString())
    names = [value.name for value in session.get_inputs()]
    [result] = session.run(None, dict(zip(names, jax.tree.leaves(inputs))))
    return np.allclose(result, function(*inputs), atol=1e-5)


def _state(program: Callable[..., Any]) -> list[StateInput]:
    weights = filter(eqx.is_inexact_array, jax.tree.leaves(program))
    return [StateInput(weight, f"w{index}") for index, weight in enumerate(weights)]


@pytest.mark.parametrize(
    "program",
    [
        lambda: jax.tree_util.Partial(_layers, _weights()),
        lambda: jax.tree_util.Partial(_layers, OrderedDict(_weights())),
        lambda: jax.tree_util.Partial(_layers, defaultdict(list, _weights())),
        lambda: jax.tree_util.Partial(_layers, FrozenDict(_weights())),
        lambda: jax.tree_util.Partial(lambda x, y: _layers(x[0], y), [_weights()]),
        lambda: _EquinoxModel(_weights()),
        _FlaxModel,
    ],
    ids=[
        "dict",
        "OrderedDict",
        "defaultdict",
        "FrozenDict",
        "dict in a list",
        "Equinox",
        "Flax",
    ],
)
def test_declared_state(program: Callable[[], Callable[..., Any]]) -> None:
    function = program()
    model = to_onnx(function, [_X.shape], state=_state(function))
    assert len(model.graph.input) == 1 + len(_state(function))
    assert _is_equal(function, model, [_X])


def test_inputs() -> None:
    weights = {name: np.asarray(value) for name, value in _weights().items()}
    shapes = {name: value.shape for name, value in weights.items()}
    for inputs in ([weights, _X], [shapes, _X.shape]):
        model = to_onnx(_layers, inputs)
        # The inputs themselves have the order of JAX.
        names = [value.name for value in model.graph.input]
        assert names == ["in_0.first", "in_0.last", "in_0.second", "in_1"]
        assert _is_equal(_layers, model, [weights, _X])


@pytest.mark.parametrize("transform", [lambda call: call, nnx.remat, nnx.jit])
def test_inputs_and_state(transform: Callable[[Any], Any]) -> None:
    layers = _FlaxModel(transform(lambda layer, x: layer(x)))

    def model(layers: _FlaxModel, shift: _Weights, x: jax.Array) -> jax.Array:
        return layers(x) + shift["b"] - 2 * shift["a"]

    program = jax.tree_util.Partial(model, layers)
    shift = {"b": _X + 1, "a": _X * 2}
    exported = to_onnx(program, [shift, _X], state=_state(program))
    assert _is_equal(program, exported, [shift, _X])
    products = [node.name for node in exported.graph.node if node.op_type == "Gemm"]
    assert products == [f"{name}/Gemm_0" for name in _NAMES]


@onnx_function
class _Store(nnx.Module):
    def __init__(self) -> None:
        self.parts = nnx.data({"b": jnp.zeros(4), "a": jnp.zeros(4)})

    def __call__(self, x: jax.Array) -> jax.Array:
        self.parts = nnx.data({"b": x + 1, "a": x * 2})
        return x


@onnx_function
def _parts(weights: _Weights, x: jax.Array) -> dict[str, jax.Array]:
    return {"b": _layers(weights, x), "a": x * 2}


def test_functions() -> None:
    def program(x: jax.Array) -> jax.Array:
        store = _Store()
        x = store(x)
        for parts in (store.parts, _parts(_weights(), x)):
            for factor, part in enumerate(parts.values(), 1):
                x = x + factor * part
        return x

    model = to_onnx(program, [_X.shape])
    assert {function.name for function in model.functions} == {"_Store", "_parts"}
    assert _is_equal(program, model, [_X])
