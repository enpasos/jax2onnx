# tests/extra_tests/faithful/test_own_implementations.py

"""Operations without a plugin that JAX computes with other operations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
from jax import lax
from jax.experimental import sparse
import jax.numpy as jnp
import numpy as np
import pytest

from jax2onnx import onnx_function, to_onnx
from jax2onnx._compat.jax import Primitive
from tests.extra_tests.helpers.runtime import assert_matches_jax

_X = np.random.default_rng(0).normal(size=(4, 3)).astype(np.float32)
_WEIGHT = np.random.default_rng(1).normal(size=(3, 3)).astype(np.float32)


@jax.custom_batching.custom_vmap
def _layer(x: jax.Array) -> jax.Array:
    return jnp.tanh(x @ _WEIGHT)


@_layer.def_vmap
def _layer_of_a_batch(
    axis_size: int, in_batched: list[bool], x: jax.Array
) -> tuple[jax.Array, bool]:
    return jnp.tanh(x @ _WEIGHT), True


@onnx_function
def _two_layers(x: jax.Array) -> jax.Array:
    return _layer(_layer(x))


def _scaled(x: jax.Array) -> jax.Array:
    return lax.composite(lambda x, *, scale: x * scale, name="example.scale")(
        x, scale=np.float32(3)
    )


def _cube_root(x: jax.Array) -> jax.Array:
    def solve(f: Callable[[jax.Array], jax.Array], start: jax.Array) -> jax.Array:
        return lax.fori_loop(
            0, 30, lambda _, y: y - f(y) / (3 * y**2 + 1e-6), start + 1
        )

    return lax.custom_root(
        lambda y: y**3 - x, x, solve, lambda g, y: y / g(jnp.ones_like(y))
    )


def _divided(x: jax.Array) -> jax.Array:
    def divide(divisor: Any, x: jax.Array) -> jax.Array:
        return x / divisor

    return jax.custom_derivatives.linear_call(divide, divide, 2.0, x)


def _derivative_of_a_checkpoint(x: jax.Array) -> jax.Array:
    def loop(x: jax.Array) -> jax.Array:
        return lax.scan(lambda x, _: (jnp.sin(x), None), x, None, length=2)[0]

    return jax.grad(lambda x: jnp.sum(jnp.tanh(jax.checkpoint(loop)(x))))(x)


@pytest.mark.parametrize(
    "function",
    [
        lambda x: _layer(x),
        lambda x: jax.vmap(lambda row: _layer(row))(x),
        lambda x: lax.scan(lambda state, row: (state + _layer(row), state), x[0], x),
        lambda x: lax.cond(x[0, 0] > 0, lambda y: _layer(y), lambda y: y, x),
        lambda x: _two_layers(x) + _two_layers(x + 1),
        _scaled,
        lambda x: _cube_root(jnp.abs(x[0, 0]) + 1),
        _divided,
        _derivative_of_a_checkpoint,
    ],
    ids=[
        "custom_vmap",
        "custom_vmap in vmap",
        "custom_vmap in scan",
        "custom_vmap in cond",
        "custom_vmap in onnx_function",
        "composite",
        "custom_root",
        "linear_call",
        "derivative of a checkpoint",
    ],
)
@pytest.mark.parametrize("batch", [4, "B"])
def test_operations_with_a_body_match_jax(
    function: Callable[[jax.Array], Any], batch: int | str
) -> None:
    assert_matches_jax(function, _X, specs=[(batch, 3)], rtol=1e-5, atol=1e-6)


def test_composites_of_complex_numbers_match_jax() -> None:
    def rotated(z: jax.Array) -> jax.Array:
        return lax.composite(lambda z: z * jnp.exp(1j * z.real), name="example.turn")(z)

    assert_matches_jax(rotated, _X + 1j * _X[::-1], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("storage", ["BCOO", "BCSR", "COO", "CSR"])
def test_products_with_a_sparse_matrix_match_jax(storage: str) -> None:
    dense = np.zeros((5, 4), np.float32)
    dense[[0, 1, 1, 4], [3, 0, 2, 1]] = [1.5, -2, 0.5, 3]
    matrix = getattr(sparse, storage).fromdense(jnp.asarray(dense))

    model = assert_matches_jax(lambda x: matrix @ x, _X, rtol=1e-6)
    # The size of the graph does not depend on the matrix.
    assert len(model.graph.node) <= 4
    assert_matches_jax(lambda x: matrix @ x, _X, specs=[(4, "N")], rtol=1e-6)
    assert_matches_jax(lambda x: matrix @ x[:, 0], _X, rtol=1e-6)


def test_operations_on_sparse_matrices_match_jax() -> None:
    dense = np.where(_X > 0, _X, 0)
    matrix = sparse.BCOO.fromdense(dense)

    def combined(values: jax.Array) -> list[jax.Array]:
        other = sparse.BCOO((values, matrix.indices), shape=matrix.shape)
        square = matrix.T @ other
        return [other.todense(), (matrix + other).todense(), square.todense()]

    assert_matches_jax(combined, np.asarray(matrix.data) + 1, rtol=1e-6)


def _primitive(name: str, implementation: Callable[..., Any]) -> Primitive:
    """A primitive of another library, which JAX runs with ``implementation``."""
    primitive = Primitive(name)
    primitive.def_impl(implementation)
    primitive.def_abstract_eval(lambda x, **_: x)
    return primitive


def test_primitives_of_other_libraries_use_their_implementation() -> None:
    softsign = _primitive(
        "example.softsign", lambda x, *, scale: scale * x / (1 + jnp.abs(x))
    )
    model = assert_matches_jax(lambda x: softsign.bind(x, scale=2.0), _X, rtol=1e-6)
    assert [node.op_type for node in model.graph.node] == ["Mul", "Abs", "Add", "Div"]


def test_an_implementation_that_needs_concrete_numbers_is_refused() -> None:
    sine = _primitive("example.sine", lambda x: np.sin(np.asarray(x)))
    with pytest.raises(NotImplementedError, match="'example.sine'") as error:
        to_onnx(lambda x: sine.bind(x), [(3,)])
    assert isinstance(error.value.__cause__, jax.errors.TracerArrayConversionError)


def test_an_implementation_that_calls_itself_is_refused() -> None:
    compiled = _primitive("example.compiled", lambda x: jax.jit(compiled.bind)(x))
    with pytest.raises(NotImplementedError, match="'example.compiled'"):
        to_onnx(lambda x: compiled.bind(x), [(3,)])


def test_prints_and_debug_callbacks_are_left_out() -> None:
    printed: list[Any] = []

    def debugged(x: jax.Array) -> jax.Array:
        jax.debug.print("first number: {}", x[0, 0])
        jax.debug.callback(printed.append, x)
        return lax.fori_loop(0, 2, lambda i, y: _print_and_add(i, y), x)

    def _print_and_add(i: jax.Array, y: jax.Array) -> jax.Array:
        jax.debug.callback(printed.append, i)
        return y + 1

    with pytest.warns(UserWarning, match="jax.debug.print"):
        model = to_onnx(debugged, [(4, 3)])
    assert not printed
    assert [node.op_type for node in model.graph.node] == ["Loop"]
    with pytest.warns(UserWarning, match="jax.debug.print"):
        assert_matches_jax(debugged, _X)


@pytest.mark.parametrize(
    "callback",
    [
        lambda x: jax.pure_callback(np.sin, x, x),
        lambda x: jax.experimental.io_callback(np.sin, x, x),
    ],
    ids=["pure_callback", "io_callback"],
)
def test_calls_of_python_code_are_refused(
    callback: Callable[[jax.Array], jax.Array],
) -> None:
    with pytest.raises(NotImplementedError, match="it calls a Python function"):
        to_onnx(callback, [(3,)])
