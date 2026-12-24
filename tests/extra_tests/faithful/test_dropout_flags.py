# tests/extra_tests/faithful/test_dropout_flags.py

"""Dropout that a model decides about when it runs, or that is always active.

The models run in default sessions. ONNX Runtime 1.25 to 1.32 removes a dropout
node there, even an active one, unless its mask is used.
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

from jax2onnx import to_onnx

# With this many rows, a mask shared by each row never drops all or none of them.
_X = np.ones((128, 4), dtype=np.float32)
_FLAG = jax.ShapeDtypeStruct((), jnp.bool_)

Dropout = Callable[[jax.Array, Any], jax.Array]


def _equinox(x: jax.Array, inference: Any) -> jax.Array:
    return eqx.nn.Dropout(0.5)(x, inference=inference)


def _nnx(x: jax.Array, inference: Any) -> jax.Array:
    return nnx.Dropout(0.5)(x, deterministic=inference)


def _nnx_shared_mask(x: jax.Array, inference: Any) -> jax.Array:
    return nnx.Dropout(0.5, broadcast_dims=(-1,))(x, deterministic=inference)


def _linen(x: jax.Array, inference: Any) -> jax.Array:
    return nn.Dropout(0.5).apply({}, x, deterministic=inference)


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


@pytest.mark.parametrize("dropout", [_equinox, _nnx, _linen])
def test_always_active_dropout_of_the_runtime(dropout: Dropout) -> None:
    model = to_onnx(
        lambda x: jnp.abs(dropout(jnp.abs(x), False)), [_X], prng_mode="onnx"
    )
    dropped = _run(model, _X)
    assert 0 < np.count_nonzero(dropped == 0) < _X.size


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
