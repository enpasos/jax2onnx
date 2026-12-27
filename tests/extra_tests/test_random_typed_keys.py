# tests/extra_tests/test_random_typed_keys.py

"""Typed PRNG keys export in every prng_mode, as their uint32 key data."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest
from jax.sharding import PartitionSpec as P

from jax2onnx import onnx_function
from jax2onnx.user_interface import to_onnx

ort = pytest.importorskip("onnxruntime")

_W = jax.random.wrap_key_data
_KEY = np.asarray([0, 3], dtype=np.uint32)
_X = np.ones((2,), dtype=np.float32)
_CAPTURED_KEY = jax.random.key(7)
# ONNX Runtime 1.31.1 and 1.32.0 have no kernels for the opset-22 random
# operators of the default mode; see docs/about/dependencies.md.
_DEFAULT_MODE_OPSET = 21


@onnx_function
def _add_noise(x: Any, key: Any) -> Any:
    return x + jax.random.normal(key, x.shape)


@onnx_function
def _add_noise_from_split(x: Any, key: Any) -> Any:
    _, sub = jax.random.split(key)
    return x + jax.random.normal(sub, x.shape)


@onnx_function
def _second_split_key(key: Any) -> Any:
    return jax.random.split(key)[1]


@onnx_function
def _bits_from_split(key: Any) -> Any:
    _, sub = jax.random.split(key)
    return jax.random.bits(sub, (3,))


def _unpack_split(k: Any) -> Any:
    k1, k2 = jax.random.split(_W(k))
    return jax.random.normal(k1, (2,)) + jax.random.normal(k2, (2,))


def _fori_key_carry(k: Any) -> Any:
    def body(_: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        key, total = carry
        key, sub = jax.random.split(key)
        return key, total + jax.random.normal(sub, (2,))

    return jax.lax.fori_loop(0, 3, body, (_W(k), jnp.zeros(2)))[1]


def _scan_key_carry(k: Any) -> Any:
    def body(key: Any, _: Any) -> tuple[Any, Any]:
        key, sub = jax.random.split(key)
        return key, jax.random.normal(sub, ())

    return jax.lax.scan(body, _W(k), None, length=3)[1]


def _shard_map_bits(k: Any) -> Any:
    """A key passed into ``shard_map``, whose body is not re-traced on its own."""
    mesh = jax.make_mesh((1,), ("x",))

    @partial(jax.shard_map, mesh=mesh, in_specs=P(), out_specs=P())
    def body(key: Any) -> Any:
        return jax.random.bits(key, (3,))

    return body(jax.random.split(_W(k))[1])


def _bernoulli_and_categorical(k: Any) -> Any:
    k1, k2 = jax.random.split(_W(k))
    return jax.random.bernoulli(k1, 0.3, (4,)), jax.random.categorical(
        k2, jnp.zeros((2, 3))
    )


def _checkpointed_loop(x: Any, k: Any) -> Any:
    key = _W(k)

    def loop(x: Any) -> Any:
        return jax.lax.scan(lambda x, _: (_add_noise(x, key), None), x, None, 2)[0]

    return jax.checkpoint(loop)(x)


def _checkpointed_branch(x: Any, k: Any) -> Any:
    key = _W(k)

    def branch(x: Any) -> Any:
        return jax.lax.cond(x[0] > 0, lambda x: _add_noise(x, key), jnp.sin, x)

    return jax.checkpoint(branch)(x)


# Each case: function, inputs. The default mode ignores the key when it draws,
# so these cases compare shapes and dtypes with JAX.
_DEFAULT_MODE_CASES: dict[str, tuple[Callable[..., Any], list[np.ndarray]]] = {
    "unpack_split": (_unpack_split, [_KEY]),
    "index_split": (
        lambda k: jax.random.normal(jax.random.split(_W(k))[1], (2,)),
        [_KEY],
    ),
    "index_split_3": (
        lambda k: jax.random.uniform(jax.random.split(_W(k), 3)[2], (3,)),
        [_KEY],
    ),
    "scan_over_keys": (
        lambda k: jax.lax.scan(
            lambda c, key: (c + jax.random.normal(key, (2,)), c),
            jnp.zeros(2),
            jax.random.split(_W(k), 4),
        )[1],
        [_KEY],
    ),
    "scan_key_carry": (_scan_key_carry, [_KEY]),
    "fori_key_carry": (_fori_key_carry, [_KEY]),
    "cond_key": (
        lambda k, x: jax.random.normal(
            jax.lax.cond(
                x[0] > 0, lambda key: jax.random.split(key)[0], lambda key: key, _W(k)
            ),
            (2,),
        ),
        [_KEY, _X],
    ),
    "captured_typed_key": (
        lambda x: x + jax.random.normal(jax.random.split(_CAPTURED_KEY)[0], x.shape),
        [_X],
    ),
    "bernoulli_and_categorical": (_bernoulli_and_categorical, [_KEY]),
    "truncated_normal": (
        lambda k: jax.random.truncated_normal(
            jax.random.split(_W(k))[0], -1.0, 1.0, (2,)
        ),
        [_KEY],
    ),
    "randint": (
        lambda k: jax.random.randint(jax.random.split(_W(k))[1], (3,), 0, 10),
        [_KEY],
    ),
    "onnx_function_key_argument": (lambda x, k: _add_noise(x, _W(k)), [_X, _KEY]),
    "onnx_function_splits_inside": (
        lambda x, k: _add_noise_from_split(x, _W(k)),
        [_X, _KEY],
    ),
    "checkpointed_loop": (_checkpointed_loop, [_X, _KEY]),
    "checkpointed_branch": (_checkpointed_branch, [_X, _KEY]),
    "shard_map_key_operand": (_shard_map_bits, [_KEY]),
    "rbg_key_index": (
        lambda k: jax.random.normal(_W(k, impl="rbg")[1], (2,)),
        [np.arange(12, dtype=np.uint32).reshape(3, 4)],
    ),
}


def _run(
    fn: Callable[..., Any], inputs: list[np.ndarray], prng_mode: str
) -> tuple[Any, list[np.ndarray]]:
    opset = _DEFAULT_MODE_OPSET if prng_mode == "onnx" else 23
    model = to_onnx(fn, inputs, prng_mode=prng_mode, opset=opset)  # type: ignore[arg-type]
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    names = [inp.name for inp in session.get_inputs()]
    return model, session.run(None, dict(zip(names, inputs)))


@pytest.mark.parametrize("name", sorted(_DEFAULT_MODE_CASES))
def test_typed_keys_export_in_default_mode(name: str) -> None:
    fn, inputs = _DEFAULT_MODE_CASES[name]
    _, got = _run(fn, inputs, "onnx")
    expected = jax.tree_util.tree_leaves(fn(*inputs))
    assert len(got) == len(expected)
    for g, e in zip(got, expected):
        assert g.shape == np.shape(e)
        assert g.dtype == np.asarray(e).dtype


# Both modes split with Threefry, so key data that only went through splits
# and structural operations is exact in both.
_KEY_DATA_CASES: dict[str, tuple[Callable[..., Any], list[np.ndarray]]] = {
    "reversed_split": (
        lambda k: jax.random.key_data(jax.random.split(_W(k), 4)[::-1][1:3]),
        [_KEY],
    ),
    "unpacked_split": (
        lambda k: jax.random.key_data(jnp.stack(list(jax.random.split(_W(k), 3)))),
        [_KEY],
    ),
    "onnx_function_returns_key": (
        lambda k: jax.random.key_data(_second_split_key(_W(k))),
        [_KEY],
    ),
}


@pytest.mark.parametrize("prng_mode", ["onnx", "threefry"])
@pytest.mark.parametrize("name", sorted(_KEY_DATA_CASES))
def test_key_data_after_structural_operations_matches_jax(
    name: str, prng_mode: str
) -> None:
    fn, inputs = _KEY_DATA_CASES[name]
    _, (got,) = _run(fn, inputs, prng_mode)
    np.testing.assert_array_equal(got, np.asarray(fn(*inputs)))


def test_rbg_keys_keep_all_four_words_in_default_mode() -> None:
    def fn(k: Any) -> Any:
        return jax.random.key_data(_W(k, impl="rbg")[::-1])

    data = np.arange(12, dtype=np.uint32).reshape(3, 4)
    _, (got,) = _run(fn, [data], "onnx")
    np.testing.assert_array_equal(got, np.asarray(fn(data)))


def test_shard_map_with_typed_key_matches_jax_in_threefry_mode() -> None:
    _, (got,) = _run(_shard_map_bits, [_KEY], "threefry")
    np.testing.assert_array_equal(got, np.asarray(_shard_map_bits(_KEY)))


@pytest.mark.parametrize("fn", [_checkpointed_loop, _checkpointed_branch])
def test_key_in_a_checkpoint_matches_jax_in_threefry_mode(
    fn: Callable[..., Any],
) -> None:
    _, (got,) = _run(fn, [_X, _KEY], "threefry")
    np.testing.assert_allclose(got, fn(jnp.asarray(_X), _KEY), rtol=1e-5)


@pytest.mark.parametrize("x", [_X, -_X], ids=["noise", "cos"])
def test_gradient_of_a_branch_that_creates_a_key_matches_jax(x: np.ndarray) -> None:
    @jax.checkpoint
    def noise(x: Any, key: Any) -> Any:
        return jnp.sin(x) * jax.random.uniform(key, x.shape)

    def loss(x: Any) -> Any:
        def branch(x: Any) -> Any:
            return noise(x, jax.random.split(jax.random.key(0))[1])

        # The gradient needs the key, so the other branch returns a placeholder.
        return jax.lax.cond(x[0] > 0, branch, jnp.cos, x).sum()

    try:
        want = jax.grad(loss)(jnp.asarray(x))
    except ValueError as error:  # JAX 0.8.1
        pytest.skip(f"JAX cannot compute this gradient: {error}")
    _, (got,) = _run(jax.grad(loss), [x], "threefry")
    np.testing.assert_allclose(got, want, rtol=1e-5)


def test_onnx_function_with_typed_key_matches_jax_in_threefry_mode() -> None:
    def fn(k: Any) -> Any:
        return _bits_from_split(_W(k))

    model, (got,) = _run(fn, [_KEY], "threefry")
    assert len(model.functions) == 1
    np.testing.assert_array_equal(got, np.asarray(fn(_KEY)))
