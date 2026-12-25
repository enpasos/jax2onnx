# tests/extra_tests/faithful/test_attention.py

"""Attention keeps masks, biases and scales, and the dtype in which it computes."""

from __future__ import annotations

from collections.abc import Callable
import functools
from typing import Any

import equinox as eqx
from flax import linen, nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax

_RANDOM = np.random.default_rng(0)
_X = _RANDOM.normal(size=(2, 5, 8)).astype(np.float32)
_MEMORY = _RANDOM.normal(size=(2, 4, 8)).astype(np.float32)
# Every query may look at one entry at least.
_MASK = _RANDOM.random(size=(2, 1, 5, 4)) > 0.4
_MASK[..., 0] = True
_SELF_MASK = np.tril(np.ones((5, 5), bool))[None, None]


def _heads(x: jax.Array) -> jax.Array:
    return x.reshape(*x.shape[:-1], 2, 4)


def _attention(**options: Any) -> Callable[..., jax.Array]:
    def attention(x: jax.Array, memory: jax.Array) -> jax.Array:
        keys = _heads(memory)
        return jax.nn.dot_product_attention(_heads(x), keys, keys, **options)

    return attention


_BIAS = np.linspace(-1, 1, 20, dtype=np.float32).reshape(1, 1, 5, 4)
_FUNCTIONS: dict[str, Callable[..., jax.Array]] = {
    "no mask": _attention(),
    "mask": _attention(mask=_MASK),
    "bias": _attention(bias=_BIAS),
    "bias and mask": _attention(bias=_BIAS, mask=_MASK),
    "causal": _attention(is_causal=True),
    "causal with a mask": _attention(is_causal=True, mask=_MASK),
    "scale": _attention(scale=0.3),
    "lengths": _attention(
        query_seq_lengths=np.array([5, 3], np.int32),
        key_value_seq_lengths=np.array([2, 4], np.int32),
        implementation="xla",
    ),
    "lengths of the queries": _attention(query_seq_lengths=np.array([5, 3], np.int32)),
    "lengths of the keys": _attention(key_value_seq_lengths=np.array([3, 4], np.int32)),
}


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("name", list(_FUNCTIONS))
def test_attention_function(name: str, dtype: Any) -> None:
    assert_matches_jax(
        _FUNCTIONS[name],
        _X.astype(dtype),
        _MEMORY.astype(dtype),
        atol=1e-2 if dtype == np.float16 else 1e-5,
    )


def _nnx(**options: Any) -> nnx.MultiHeadAttention:
    return nnx.MultiHeadAttention(2, 8, decode=False, rngs=nnx.Rngs(0), **options)


def _nnx_layer(**options: Any) -> Callable[..., jax.Array]:
    layer = _nnx(**options)
    return lambda x, memory, mask: layer(x, memory, mask=mask)


def _doubled(
    query: jax.Array, key: jax.Array, value: jax.Array, **options: Any
) -> jax.Array:
    return 2 * nnx.dot_product_attention(query, key, value, mask=options["mask"])


def _linen_layer(**options: Any) -> Callable[..., jax.Array]:
    layer = linen.MultiHeadDotProductAttention(2, **options)
    variables = layer.init(jax.random.key(0), jnp.ones((2, 5, 8)), jnp.ones((2, 4, 8)))
    return lambda x, memory, mask: layer.apply(variables, x, memory, mask=mask)


def _equinox_layer() -> Callable[..., jax.Array]:
    layer = eqx.nn.MultiheadAttention(2, 8, key=jax.random.key(0))
    return lambda x, memory, mask: jax.vmap(layer)(x, memory, memory, mask[:, 0])


_LAYERS: dict[str, Callable[[], Callable[..., jax.Array]]] = {
    "nnx": _nnx_layer,
    "nnx with normalized queries": functools.partial(_nnx_layer, normalize_qk=True),
    "nnx with an own function": functools.partial(_nnx_layer, attention_fn=_doubled),
    "linen": _linen_layer,
    "linen without bias": functools.partial(_linen_layer, use_bias=False),
    "equinox": _equinox_layer,
}


@pytest.mark.parametrize("name", list(_LAYERS))
def test_layers_use_a_mask_from_an_input(name: str) -> None:
    layer = _LAYERS[name]()
    everything = np.ones_like(_MASK)
    assert not np.allclose(layer(_X, _MEMORY, _MASK), layer(_X, _MEMORY, everything))
    assert_matches_jax(layer, _X, _MEMORY, _MASK, atol=1e-5)


@pytest.mark.parametrize("name", ["nnx", "linen"])
def test_layers_use_a_constant_mask(name: str) -> None:
    layer = _LAYERS[name]()
    assert_matches_jax(
        lambda x: layer(x, _X[:, :4], _SELF_MASK[..., :4]), _X, atol=1e-5
    )


@pytest.mark.parametrize("mapped", ["all", "arrays", "options"])
@pytest.mark.parametrize("option", ["mask", "bias", "lengths"])
@pytest.mark.parametrize("batch", [None, 1, 3])
def test_vmap_over_attention(batch: int | None, option: str, mapped: str) -> None:
    """The batch and the head axis of a mask or a bias can have the size 1."""
    if option == "lengths" and batch is None:
        pytest.skip("JAX requires a batch axis for sequence lengths")
    rng = np.random.default_rng(0)
    axis = () if batch is None else (batch,)
    query = rng.normal(size=(2, *axis, 5, 2, 4)).astype(np.float32)
    memory = rng.normal(size=(2, *axis, 4, 2, 4)).astype(np.float32)
    if option == "lengths":
        extra = {"key_value_seq_lengths": rng.integers(1, 5, (2, *axis), np.int32)}
    else:
        shape = (2, *(() if batch is None else (1,)), 1, 5, 4)
        values = rng.normal(size=shape).astype(np.float32)
        extra = {option: values > -0.5 if option == "mask" else values}
    in_axes = {"all": (0, 0), "arrays": (0, None), "options": (None, 0)}[mapped]
    if in_axes[0] is None:
        query, memory = query[0], memory[0]
    ((keyword, values),) = extra.items()
    if in_axes[1] is None:
        values = values[0]

    def attention(query: jax.Array, memory: jax.Array, values: jax.Array) -> jax.Array:
        return jax.nn.dot_product_attention(query, memory, memory, **{keyword: values})

    assert_matches_jax(
        jax.vmap(attention, in_axes=(in_axes[0], in_axes[0], in_axes[1])),
        query,
        memory,
        values,
        atol=1e-5,
    )


@pytest.mark.parametrize("batch", [1, 3])
def test_vmap_over_a_layer_with_one_mask_for_all(batch: int) -> None:
    layer = _nnx()
    mask = nnx.make_causal_mask(np.ones((1, 5)))
    x = np.random.default_rng(0).normal(size=(2, batch, 5, 8)).astype(np.float32)
    assert_matches_jax(jax.vmap(lambda x: layer(x, mask=mask)), x, atol=1e-5)


def test_dropout_of_attention_is_off_for_inference() -> None:
    layer = _nnx(dropout_rate=0.5, deterministic=True)
    assert_matches_jax(lambda x: layer(x), _X, atol=1e-5)


def test_decoding_step_with_a_cache() -> None:
    layer = nnx.MultiHeadAttention(2, 8, decode=True, rngs=nnx.Rngs(0))
    layer.init_cache((2, 5, 8))
    graphdef, params, cache = nnx.split(layer, nnx.Param, ...)
    arrays, structure = jax.tree.flatten(cache)

    def step(x: jax.Array, *arrays: jax.Array) -> tuple[jax.Array, ...]:
        model = nnx.merge(graphdef, params, jax.tree.unflatten(structure, arrays))
        result = model(x)
        return result, *jax.tree.leaves(nnx.state(model, nnx.Not(nnx.Param)))

    _, *arrays = step(jnp.asarray(_X[:, :1]), *arrays)
    assert_matches_jax(step, _X[:, 1:2], *arrays, atol=1e-5)
