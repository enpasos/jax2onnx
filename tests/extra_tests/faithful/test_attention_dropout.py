# tests/extra_tests/faithful/test_attention_dropout.py

"""Dropout inside the attention of Flax, if a flag of the model decides about it."""

from __future__ import annotations

from collections.abc import Callable
import inspect
from typing import Any

from flax import linen, nnx
import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort
import pytest

from jax2onnx import onnx_function, to_onnx

_X = np.random.default_rng(0).normal(size=(2, 5, 8)).astype(np.float32)

Attention = Callable[[jax.Array, Any], jax.Array]


def _heads(x: jax.Array) -> jax.Array:
    return x.reshape(*x.shape[:-1], 2, 4)


def _nnx_function(**options: Any) -> Attention:
    def attend(x: jax.Array, flag: Any) -> jax.Array:
        x = _heads(x)
        return nnx.dot_product_attention(
            x, x, x, dropout_rate=0.5, deterministic=flag, **options
        )

    return attend


def _nnx_layer(**options: Any) -> Attention:
    layer = nnx.MultiHeadAttention(
        2, 8, dropout_rate=0.5, decode=False, rngs=nnx.Rngs(0)
    )
    # A module can only store its weights where it was created.
    return lambda x, flag: nnx.clone(layer)(x, deterministic=flag, **options)


def _linen_function(x: jax.Array, flag: Any) -> jax.Array:
    x = _heads(x)
    return linen.dot_product_attention(x, x, x, dropout_rate=0.5, deterministic=flag)


def _linen_layer(kind: type[linen.Module]) -> Attention:
    layer = kind(2, dropout_rate=0.5)
    variables = layer.init(jax.random.key(0), _X, deterministic=True)
    return lambda x, flag: layer.apply(variables, x, deterministic=flag)


_LAYERS: dict[str, Callable[[], Attention]] = {
    "nnx function": _nnx_function,
    "nnx": _nnx_layer,
    "nnx with sown weights": lambda: _nnx_layer(sow_weights=True),
    "linen function": lambda: _linen_function,
    "linen": lambda: _linen_layer(linen.MultiHeadDotProductAttention),
    "linen, other name": lambda: _linen_layer(linen.MultiHeadAttention),
    "linen self attention": lambda: _linen_layer(linen.SelfAttention),
}
if "is_causal" in inspect.signature(nnx.dot_product_attention).parameters:
    _LAYERS["nnx causal function"] = lambda: _nnx_function(is_causal=True)


def _in_a_function(attend: Attention) -> Attention:
    @onnx_function
    def block(x: jax.Array, deterministic: Any) -> jax.Array:
        return attend(x, deterministic)

    return block


def _under_vmap(attend: Attention) -> Attention:
    return lambda x, flag: jax.vmap(lambda x: attend(x, flag))(jnp.stack([x, -x]))


def _in_a_loop(attend: Attention) -> Attention:
    def loop(x: jax.Array, flag: Any) -> jax.Array:
        return jax.lax.scan(lambda _, x: (None, attend(x, flag)), None, x[None])[1]

    return loop


def _run(model: Any, flag: bool) -> list[np.ndarray]:
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    outputs = session.run(None, {"in_0": _X, "deterministic": np.asarray(flag)})
    return [np.asarray(output) for output in outputs]


@pytest.mark.parametrize(
    "place", [_in_a_function, _under_vmap, _in_a_loop, lambda attend: attend]
)
@pytest.mark.parametrize("name", _LAYERS)
def test_the_flag_decides(name: str, place: Callable[[Attention], Attention]) -> None:
    attend = place(_LAYERS[name]())

    def program(x: jax.Array, deterministic: bool) -> jax.Array:
        return attend(x, deterministic)

    model = to_onnx(program, [_X], input_params={"deterministic": True})
    expected = np.asarray(program(jnp.asarray(_X), True))
    [inactive], [active] = _run(model, True), _run(model, False)
    np.testing.assert_allclose(inactive, expected, atol=1e-5)
    assert not np.allclose(active, expected, atol=1e-2)


def test_the_flag_can_be_false_during_the_export() -> None:
    attend = _nnx_layer()

    def program(x: jax.Array, deterministic: bool) -> jax.Array:
        return attend(x, deterministic)

    model = to_onnx(program, [_X], input_params={"deterministic": False})
    [output] = _run(model, True)
    np.testing.assert_allclose(output, attend(jnp.asarray(_X), True), atol=1e-5)


@pytest.mark.parametrize("framework", ["nnx", "linen"])
def test_an_attribute_is_not_the_flag(framework: str) -> None:
    if framework == "nnx":
        attend = nnx.MultiHeadAttention(
            2, 8, dropout_rate=0.5, deterministic=True, decode=False, rngs=nnx.Rngs(0)
        )
    else:
        layer = linen.MultiHeadAttention(2, dropout_rate=0.5, deterministic=True)
        attend = layer.bind(layer.init(jax.random.key(0), _X))

    def program(x: jax.Array, deterministic: bool) -> tuple[jax.Array, jax.Array]:
        return attend(x), nnx.Dropout(0.5)(x, deterministic=deterministic)

    model = to_onnx(program, [_X], input_params={"deterministic": True})
    attended, dropped = _run(model, False)
    np.testing.assert_allclose(attended, attend(jnp.asarray(_X)), atol=1e-5)
    assert np.any(dropped == 0)


def test_active_dropout_next_to_a_flag_follows_the_key() -> None:
    def program(x: jax.Array, deterministic: bool) -> tuple[jax.Array, jax.Array]:
        attend = _nnx_function(dropout_rng=jax.random.key(1))
        switched = nnx.Dropout(0.5)(x, deterministic=deterministic)
        return attend(x, False), switched

    model = to_onnx(program, [_X], input_params={"deterministic": True})
    expected, _ = program(jnp.asarray(_X), True)
    for flag in (True, False):
        np.testing.assert_allclose(_run(model, flag)[0], expected, atol=1e-5)


@pytest.mark.parametrize("shared", [True, False])
def test_the_batch_and_the_heads_share_a_mask(shared: bool) -> None:
    def program(x: jax.Array, deterministic: bool) -> jax.Array:
        x = _heads(x)
        return linen.dot_product_attention_weights(
            x,
            x,
            dropout_rate=0.5,
            broadcast_dropout=shared,
            deterministic=deterministic,
        )

    model = to_onnx(program, [_X], input_params={"deterministic": True})
    dropped = _run(model, False)[0] == 0
    assert 0 < np.count_nonzero(dropped) < dropped.size
    assert bool(np.all(dropped == dropped[:1, :1])) == shared
