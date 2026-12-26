# tests/extra_tests/faithful/test_dropout_flags.py

"""Dropout that a model decides about when it runs, or that is always active.

The models run in default sessions. ONNX Runtime 1.25 to 1.32 removes a dropout
node there, even an active one, unless its mask is used. If the node reads an input
of the model and has a flag, too, such a session did not load.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
from flax import linen as nn
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort
import pytest

from jax2onnx import onnx_function, to_onnx
from tests.extra_tests.helpers.runtime import assert_matches_jax

# With this many rows, a mask shared by each row never drops all or none of them.
_X = np.ones((128, 4), dtype=np.float32)
_FLAG = jax.ShapeDtypeStruct((), jnp.bool_)

Dropout = Callable[[jax.Array, Any], jax.Array]


def _equinox(x: jax.Array, inference: Any) -> jax.Array:
    return eqx.nn.Dropout(0.5)(x, inference=inference)


def _nnx(x: jax.Array, inference: Any) -> jax.Array:
    return nnx.Dropout(0.5)(x, deterministic=inference)


def _nnx_shared_mask(x: jax.Array, inference: Any) -> jax.Array:
    dropout = nnx.Dropout(0.5, broadcast_dims=(-1,), rngs=nnx.Rngs(0))
    return dropout(x, deterministic=inference)


def _linen(x: jax.Array, inference: Any) -> jax.Array:
    return nn.Dropout(0.5).apply({}, x, deterministic=inference)


@onnx_function
def _function(x: jax.Array, inference: Any) -> jax.Array:
    return jnp.abs(nnx.Dropout(0.5)(x, deterministic=inference))


def _run(model: Any, *inputs: Any) -> np.ndarray:
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    names = [entry.name for entry in session.get_inputs()]
    assert len(names) == len(inputs)
    [output] = session.run(None, dict(zip(names, map(np.asarray, inputs))))
    return output


@pytest.mark.parametrize("dropout", [_equinox, _nnx, _nnx_shared_mask, _linen])
@pytest.mark.parametrize(
    ("apply", "inference"),
    [
        (lambda dropout, x, flag: dropout(x, flag), True),
        (lambda dropout, x, flag: jnp.abs(dropout(jnp.abs(x), flag)), True),
        (lambda dropout, x, flag: dropout(x, jnp.logical_not(flag)), False),
        (
            lambda dropout, x, flag: jax.vmap(lambda row: dropout(row, flag))(x),
            True,
        ),
        (
            lambda dropout, x, flag: jax.lax.scan(
                lambda carry, _: (dropout(carry, flag), None), x, length=2
            )[0],
            True,
        ),
    ],
    ids=["input", "between other nodes", "computed", "vmap", "scan"],
)
def test_flag_is_an_input_of_the_model(
    dropout: Dropout, apply: Callable[..., jax.Array], inference: bool
) -> None:
    model = to_onnx(lambda x, flag: apply(dropout, x, flag), [_X, _FLAG])
    assert [entry.name for entry in model.graph.input] == ["in_0", "in_1"]
    np.testing.assert_array_equal(_run(model, _X, inference), _X)
    dropped = _run(model, _X, not inference)
    assert 0 < np.count_nonzero(dropped == 0) < _X.size
    assert np.all((dropped == 0) | (dropped > 1))


@pytest.mark.parametrize("dropout", [_equinox, _nnx, _linen])
def test_array_as_a_constant_flag(dropout: Dropout) -> None:
    model = to_onnx(lambda x: dropout(x, jnp.array(True)), [_X])
    np.testing.assert_array_equal(_run(model, _X), _X)


@pytest.mark.parametrize("dropout", [_equinox, _nnx, _nnx_shared_mask, _linen])
def test_flag_in_input_params(dropout: Dropout) -> None:
    def function(x: jax.Array, *, inference: bool) -> jax.Array:
        return jnp.abs(dropout(x, inference))

    name = "inference" if dropout is _equinox else "deterministic"
    model = to_onnx(
        lambda x, **flags: function(x, inference=flags[name]),
        [_X],
        input_params={name: True},
    )
    assert [entry.name for entry in model.graph.input] == ["in_0", name]
    np.testing.assert_array_equal(_run(model, _X, True), _X)
    assert 0 < np.count_nonzero(_run(model, _X, False) == 0) < _X.size


def test_flag_of_an_onnx_function() -> None:
    model = to_onnx(lambda x, flag: _function(x, ~flag), [_X, _FLAG])
    assert [function.name for function in model.functions] == ["_function"]
    np.testing.assert_array_equal(_run(model, _X, False), _X)
    assert 0 < np.count_nonzero(_run(model, _X, True) == 0) < _X.size
    fixed = to_onnx(lambda x: _function(x, False), [_X], prng_mode="onnx")
    assert 0 < np.count_nonzero(_run(fixed, _X) == 0) < _X.size


def test_only_the_declared_flag_becomes_an_input() -> None:
    def function(x: jax.Array, *, deterministic: bool) -> jax.Array:
        always_active = nnx.Dropout(0.5)(x, deterministic=False)
        return jnp.stack(
            [nnx.Dropout(0.5)(x, deterministic=deterministic), always_active]
        )

    model = to_onnx(
        function, [_X], input_params={"deterministic": True}, prng_mode="onnx"
    )
    plain, active = _run(model, _X, True)
    np.testing.assert_array_equal(plain, _X)
    assert np.any(active == 0)
    plain, active = _run(model, _X, False)
    assert np.any(plain == 0) and np.any(active == 0)


@onnx_function
def _scaled_dropout(
    x: jax.Array, deterministic: bool, scale: float, mode: str, absolute: bool
) -> jax.Array:
    x = nnx.Dropout(0.5)(x, deterministic=deterministic) * scale
    x = x + 1 if mode == "shifted" else x
    return jnp.abs(x) if absolute else x


def test_only_a_flag_that_can_change_becomes_an_input() -> None:
    model = to_onnx(
        lambda x, **settings: _scaled_dropout(x, **settings),
        [_X],
        input_params={
            "deterministic": True,
            "scale": 2.5,
            "mode": "shifted",
            "absolute": False,  # Python code needs the value.
        },
    )
    assert [entry.name for entry in model.graph.input] == ["in_0", "deterministic"]
    (function,) = model.functions
    assert list(function.input) == ["x", "deterministic"]
    np.testing.assert_allclose(_run(model, _X, True), _X * 2.5 + 1)
    assert 0 < np.count_nonzero(_run(model, _X, False) == 1) < _X.size


@onnx_function
def _double(x: jax.Array, active: bool) -> jax.Array:
    return x * 2 if active else x


@onnx_function
class _RemembersFlag(nnx.Module):
    def __init__(self) -> None:
        self.active = False

    def __call__(self, x: jax.Array, active: bool) -> jax.Array:
        self.active = active  # Flax accepts no array for this attribute.
        return x * 2


@pytest.mark.parametrize(
    "function", [_double, lambda x, active: _RemembersFlag()(x, active)]
)
def test_a_flag_that_python_code_needs_is_fixed(function: Dropout) -> None:
    model = to_onnx(
        lambda x, active: function(x, active), [_X], input_params={"active": True}
    )
    assert [entry.name for entry in model.graph.input] == ["in_0"]
    np.testing.assert_allclose(_run(model, _X), _X * 2)


@onnx_function
class _Shifted(nnx.Module):
    """Uses and changes the state of the module."""

    def __init__(self) -> None:
        self.shift = nnx.Variable(jnp.zeros(4))
        self.factor = 1.0

    def __call__(self, x: jax.Array, deterministic: bool) -> jax.Array:
        x = nnx.Dropout(0.5)(x, deterministic=deterministic)
        result = x * self.factor + self.shift.get_value()
        self.shift.set_value(self.shift.get_value() + 1)
        return result


def _with_state(layer: Any, x: jax.Array, deterministic: bool) -> tuple[Any, Any]:
    before = layer.shift.get_value()
    layer.shift.set_value(x[0])
    layer.factor = 3.0
    result = layer(layer(x, deterministic), deterministic)
    layer.factor = 1.0
    shift = layer.shift.get_value()
    layer.shift.set_value(before)
    return result, shift


@onnx_function
def _centered(x: jax.Array, deterministic: bool) -> jax.Array:
    """Computes something else for a batch than for its rows."""
    return nnx.Dropout(0.5)(x - x.mean(), deterministic=deterministic)


def _under_vmap(layer: Any, x: jax.Array, deterministic: bool) -> jax.Array:
    return jax.vmap(lambda row: _centered(row, deterministic))(x)


@pytest.mark.parametrize("program", [_with_state, _under_vmap])
def test_a_function_with_a_flag_computes_what_its_call_computes(
    program: Callable[..., Any],
) -> None:
    x = np.arange(512, dtype=np.float32).reshape(128, 4)
    layer = _Shifted()
    model = to_onnx(
        lambda x, deterministic: program(layer, x, deterministic),
        [x],
        input_params={"deterministic": True},
    )
    assert [entry.name for entry in model.graph.input] == ["in_0", "deterministic"]
    assert all("deterministic" in function.input for function in model.functions)
    assert len(model.functions) > 0
    expected = jax.tree.leaves(program(layer, jnp.asarray(x), True))
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    outputs = session.run(None, {"in_0": x, "deterministic": np.asarray(True)})
    for output, wanted in zip(outputs, expected, strict=True):
        np.testing.assert_allclose(output, wanted, rtol=1e-5)
    dropped = session.run(None, {"in_0": x, "deterministic": np.asarray(False)})
    assert not np.allclose(dropped[0], expected[0])


def _loss(framework: str, rate: float, x: jax.Array, flag: Any) -> jax.Array:
    key = jax.random.key(0)
    if framework == "equinox":
        y = eqx.nn.Dropout(rate)(x, inference=flag, key=key)
    elif framework == "nnx":
        y = nnx.Dropout(rate, rngs=nnx.Rngs(0))(x, deterministic=flag)
    else:
        layer = nn.Dropout(rate, deterministic=flag)
        y = layer.apply({}, x, rngs={"dropout": key})
    return jnp.sum(y**2)


@pytest.mark.parametrize("framework", ["equinox", "nnx", "linen"])
@pytest.mark.parametrize("rate", [0.5, 0.0])
def test_derivative_of_a_dropout(framework: str, rate: float) -> None:
    def derivative(x: jax.Array, flag: Any) -> jax.Array:
        return jax.grad(jax.jit(lambda x: _loss(framework, rate, x, flag)))(x)

    for flag in (True, False):
        assert_matches_jax(lambda x: derivative(x, flag), _X)
    if rate == 0:
        model = to_onnx(derivative, [_X, _FLAG], prng_mode="onnx")
        np.testing.assert_array_equal(_run(model, _X, False), 2 * _X)
        return
    with pytest.raises(NotImplementedError, match="Use prng_mode='threefry'"):
        to_onnx(lambda x: derivative(x, False), [_X], prng_mode="onnx")
    with pytest.raises(NotImplementedError, match="Pass True or False"):
        to_onnx(derivative, [_X, _FLAG])


def _attend(x: jax.Array, deterministic: Any) -> jax.Array:
    return nnx.dot_product_attention(
        x,
        x,
        x,
        dropout_rate=0.5,
        deterministic=deterministic,
        dropout_rng=jax.random.key(1),
    )


@onnx_function
def _attention_block(x: jax.Array, inactive: bool) -> jax.Array:
    return _attend(x, inactive)


@pytest.mark.parametrize("attention", [_attend, _attention_block])
def test_a_flag_decides_about_the_dropout_of_the_attention(attention: Dropout) -> None:
    x = np.random.default_rng(0).normal(size=(2, 5, 2, 4)).astype(np.float32)
    name = "deterministic" if attention is _attend else "inactive"
    expected = np.asarray(_attend(jnp.asarray(x), True))
    for model in (
        to_onnx(lambda x, **flags: attention(x, *flags.values()), [x], {name: True}),
        to_onnx(attention, [x, _FLAG]),
    ):
        assert len(model.graph.input) == 2
        np.testing.assert_allclose(_run(model, x, True), expected, atol=1e-5)
        assert not np.allclose(_run(model, x, False), expected, atol=1e-5)


def test_dropout_next_to_a_flag_follows_the_key() -> None:
    x = np.random.default_rng(0).normal(size=(2, 5, 2, 4)).astype(np.float32)

    def function(x: jax.Array, deterministic: bool) -> tuple[jax.Array, jax.Array]:
        active = nnx.Dropout(0.5, rngs=nnx.Rngs(0))
        switched = nnx.Dropout(0.5)(x, deterministic=deterministic)
        return switched, active(_attend(x, False), deterministic=False)

    model = to_onnx(function, [x], input_params={"deterministic": True})
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    outputs = session.run(None, {"in_0": x, "deterministic": np.asarray(True)})
    for output, expected in zip(outputs, function(jnp.asarray(x), True), strict=True):
        np.testing.assert_allclose(output, expected, atol=1e-5)


def test_a_function_returns_its_flag_as_a_python_value() -> None:
    @onnx_function
    def block(x: jax.Array, deterministic: bool) -> tuple[jax.Array, bool]:
        return nnx.Dropout(0.5)(x, deterministic=deterministic), deterministic

    def function(x: jax.Array, deterministic: bool) -> jax.Array:
        result, returned = block(x, deterministic)
        return result * 3 if returned else result

    model = to_onnx(function, [_X], input_params={"deterministic": True})
    np.testing.assert_allclose(_run(model, _X, True), _X * 3)
    assert 0 < np.count_nonzero(_run(model, _X, False) == 0) < _X.size


class _LinenNoise(nn.Module):
    @nn.compact
    def __call__(self, x: jax.Array, quiet: bool) -> jax.Array:
        noise = jax.random.normal(self.make_rng("noise"), x.shape)
        return x if quiet else x + noise


class _NnxNoise(nnx.Module):
    def __init__(self) -> None:
        self.rngs = nnx.Rngs(0)

    def __call__(self, x: jax.Array, quiet: bool) -> jax.Array:
        noise = jax.random.normal(self.rngs.noise(), x.shape)
        return x if quiet else x + noise


def _linen_noise(noise: Callable[[], Any], x: jax.Array, quiet: bool) -> jax.Array:
    class Model(nn.Module):
        @nn.compact
        def __call__(self, x: jax.Array) -> jax.Array:
            layer = noise()
            return layer(layer(x, quiet), quiet)

    return Model().apply({}, x, rngs={"noise": jax.random.key(1)})


def _nnx_noise(noise: Callable[[], Any], x: jax.Array, quiet: bool) -> jax.Array:
    layer = noise()
    return layer(layer(x, quiet), quiet)


@pytest.mark.parametrize(
    ("program", "noise"), [(_linen_noise, _LinenNoise), (_nnx_noise, _NnxNoise)]
)
def test_a_flag_does_not_change_the_random_numbers(
    program: Callable[..., jax.Array], noise: type
) -> None:
    # The first attempt to record a call draws a number and then needs the flag.
    expected = program(noise, jnp.asarray(_X), False)
    decorated = onnx_function(type(noise.__name__, (noise,), {}))
    model = to_onnx(
        lambda x, quiet: program(decorated, x, quiet),
        [_X],
        input_params={"quiet": False},
        prng_mode="threefry",
    )
    assert len(model.functions) > 0
    np.testing.assert_allclose(_run(model, _X), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dropout", [_equinox, _nnx, _nnx_shared_mask, _linen])
def test_always_active_dropout_of_the_runtime(dropout: Dropout) -> None:
    model = to_onnx(
        lambda x: jnp.abs(dropout(jnp.abs(x), False)), [_X], prng_mode="onnx"
    )
    dropped = _run(model, _X)
    assert 0 < np.count_nonzero(dropped == 0) < _X.size
    assert not np.array_equal(dropped, _run(model, _X))


def test_axes_that_share_a_mask() -> None:
    model = to_onnx(lambda x: _nnx_shared_mask(x, False), [("B", 4)], prng_mode="onnx")
    dropped = _run(model, _X) == 0
    np.testing.assert_array_equal(dropped, np.repeat(dropped[:, :1], 4, axis=1))


def test_random_numbers_of_the_call_follow_the_key() -> None:
    def function(x: jax.Array) -> jax.Array:
        return nnx.Dropout(0.5, deterministic=False)(x, rngs=nnx.Rngs(0))

    model = to_onnx(function, [_X], prng_mode="threefry")
    np.testing.assert_array_equal(_run(model, _X), function(jnp.asarray(_X)))


def test_dropout_in_a_compile_time_calculation_follows_the_key() -> None:
    def mask() -> jax.Array:
        return nnx.Dropout(0.5)(
            jnp.ones(_X.shape), deterministic=False, rngs=nnx.Rngs(0)
        )

    def function(x: jax.Array) -> jax.Array:
        with jax.ensure_compile_time_eval():
            constant = mask()
        return x * constant

    model = to_onnx(function, [_X], prng_mode="onnx")
    np.testing.assert_array_equal(_run(model, _X), _X * np.asarray(mask()))
