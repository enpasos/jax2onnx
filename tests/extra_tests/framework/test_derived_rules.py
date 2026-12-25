# tests/extra_tests/framework/test_derived_rules.py

"""JAX transforms every patched function, also after ``jax.jit`` recorded it."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache, partial
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort
import pytest
from flax import linen, nnx
from jax import lax
from jax.extend.core import Primitive
from jax.interpreters import ad

from jax2onnx import to_onnx
from jax2onnx.converter.conversion_api import _activate_plugin_worlds
from jax2onnx.plugins.jax._autodiff_utils import derive_missing_rules
from jax2onnx.plugins.plugin_system import leaf_plugin_classes

_X: np.ndarray = np.asarray([[0.5, -1.5, 2.0], [0.0, 3.0, -0.25]], np.float32)


@cache
def _linear() -> nnx.Linear:
    return nnx.Linear(3, 2, rngs=nnx.Rngs(0))


@pytest.fixture(autouse=True, scope="module")
def _construct_the_layer() -> None:
    """Construct it before a test traces a function that uses it."""
    _linear()


def _agrees(function: Callable[..., Any], *inputs: np.ndarray) -> None:
    expected = [np.asarray(leaf) for leaf in jax.tree.leaves(function(*inputs))]
    model = to_onnx(function, inputs)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    feeds = {
        entry.name: value
        for entry, value in zip(session.get_inputs(), inputs, strict=True)
    }
    actual = session.run(None, feeds)
    assert len(actual) == len(expected)
    for result, reference in zip(actual, expected, strict=True):
        assert result.dtype == reference.dtype
        np.testing.assert_allclose(result, reference, rtol=1e-4, atol=1e-5)


_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "reshape": lambda x: jnp.reshape(x, (3, -1)) ** 2,
    "reshape_array": lambda x: jnp.reshape(x, np.asarray([3, 2])) ** 2,
    "add_lower_rank": lambda x: jnp.add(x, x[0]) ** 2,
    "concatenate_dtypes": lambda x: jnp.concatenate([x, np.ones((1, 3), np.int32)]),
    "transpose": lambda x: jnp.transpose(x) ** 2,
    "moveaxis": lambda x: jnp.moveaxis(x, 0, -1) ** 2,
    "split": lambda x: jnp.split(x, 3, axis=1)[1] ** 2,
    "squeeze": lambda x: jnp.squeeze(x[:1]) ** 2,
    "tile": lambda x: jnp.tile(x, (2, 1)) ** 2,
    "stack": lambda x: jnp.stack([x, x * x], axis=1),
    "take": lambda x: jnp.take(x, np.asarray([0, 2]), axis=1) ** 2,
    "where": lambda x: jnp.where(x > 0, x * x, 0),
    "select": lambda x: jnp.select([x > 1, x > 0], [x * x, x], 0),
    "prod": lambda x: jnp.prod(x, axis=1),
    "power": lambda x: jnp.power(x, 2.0),
    "softmax": lambda x: jax.nn.softmax(x, where=np.asarray([True, True, False])) * x,
    "relu": lambda x: jax.nn.relu(x) * x,
    "nnx_relu": lambda x: nnx.relu(x) * x,
    "nnx_linear": lambda x: _linear()(x) ** 2,
    "linen_dense": lambda x: linen.Dense(2).apply(
        {"params": {"kernel": np.ones((3, 2), np.float32), "bias": np.ones(2)}}, x
    )
    ** 2,
    "einsum": lambda x: jnp.einsum("ij,kj->ik", x, x),
    "instance_norm": lambda x: linen.InstanceNorm(
        use_scale=False, use_bias=False
    ).apply({}, x[None, :, :, None]),
    "fori_loop": lambda x: lax.fori_loop(0, 3, lambda i, v: v * v + i, x / 4),
}


@pytest.mark.parametrize("name", _FUNCTIONS)
@pytest.mark.parametrize("recorded", [False, True], ids=["direct", "recorded"])
def test_derivatives(name: str, recorded: bool) -> None:
    function = jax.jit(_FUNCTIONS[name]) if recorded else _FUNCTIONS[name]

    def gradient(x: jax.Array) -> jax.Array:
        return jax.grad(lambda v: jnp.sum(function(v)))(x)

    _agrees(gradient, _X)
    _agrees(lambda x: jax.jvp(gradient, (x,), (x + 1,))[1], _X)


@pytest.mark.parametrize("name", _FUNCTIONS)
def test_batches_of_a_recorded_function(name: str) -> None:
    _agrees(jax.vmap(jax.jit(_FUNCTIONS[name])), np.stack([_X, _X * 0.5]))


@pytest.mark.parametrize(
    "record",
    [
        jax.checkpoint,
        lambda f: lambda x: lax.scan(lambda _, v: (None, f(v)), None, x)[1],
        lambda f: lambda x: lax.cond(x[0, 0, 0] > 0, f, lambda v: f(v) * 2, x[0]),
    ],
    ids=["checkpoint", "scan", "cond"],
)
def test_layers_in_control_flow(record: Callable[..., Any]) -> None:
    layer = _linear()
    function = record(lambda x: jnp.reshape(jax.nn.gelu(layer(x)), (-1,)))
    inputs = np.stack([_X, _X * 0.5])
    _agrees(jax.grad(lambda x: jnp.sum(function(x) ** 2)), inputs)
    _agrees(jax.vmap(function), np.stack([inputs, inputs + 1]))


def test_gradients_of_the_parameters() -> None:
    graph, parameters = nnx.split(_linear())

    def gradients(x: jax.Array) -> list[jax.Array]:
        def loss(values: nnx.State) -> jax.Array:
            return jnp.sum(nnx.merge(graph, values)(x) ** 2)

        return jax.tree.leaves(jax.grad(loss)(parameters))

    _agrees(gradients, _X)


@pytest.mark.parametrize("library", ["nnx", "linen", "equinox"])
def test_dropout(library: str) -> None:
    """The mask is drawn by the exported model, so JAX cannot differentiate it."""
    key = jax.random.key(0)

    def layer(inactive: bool) -> Callable[..., Any]:
        if library == "nnx":
            return nnx.Dropout(0.5, deterministic=inactive, rngs=nnx.Rngs(0))
        if library == "linen":
            module = linen.Dropout(0.5, deterministic=inactive)
            return lambda x: module.apply({}, x, rngs={"dropout": key})
        return partial(eqx.nn.Dropout(0.5, inference=inactive), key=key)

    def gradient(inactive: bool) -> Callable[..., Any]:
        dropout = jax.jit(layer(inactive))
        return lambda x: jax.grad(lambda v: jnp.sum(dropout(v) ** 2))(x)

    _agrees(gradient(True), _X)
    with pytest.raises(NotImplementedError, match="Dropout mask"):
        to_onnx(gradient(False), [_X.shape])


def test_batches_of_sequences() -> None:
    attention = eqx.nn.MultiheadAttention(1, 3, key=jax.random.key(0))
    mapped = jax.jit(jax.vmap(lambda x: attention(x, x, x)))
    _agrees(jax.grad(lambda x: jnp.sum(mapped(x) ** 2)), np.stack([_X, _X * 0.5]))


def test_every_primitive_of_a_plugin_gets_all_rules() -> None:
    with _activate_plugin_worlds():
        primitives = [
            primitive
            for plugin in leaf_plugin_classes()
            if (primitive := getattr(plugin, "_PRIM", None)) is not None
        ]
        assert primitives
        for primitive in primitives:
            assert primitive in ad.primitive_jvps
            assert primitive in ad.primitive_transposes


def test_rules_of_a_plugin_are_kept() -> None:
    primitive = Primitive("test.own_rule")
    rule = ad.primitive_jvps[primitive] = lambda operands, tangents: (
        operands,
        tangents,
    )
    derive_missing_rules([primitive])
    transpose = ad.primitive_transposes[primitive]
    derive_missing_rules([primitive])
    assert ad.primitive_jvps[primitive] is rule
    assert ad.primitive_transposes[primitive] is transpose
