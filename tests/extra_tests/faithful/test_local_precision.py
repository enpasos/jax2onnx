# tests/extra_tests/faithful/test_local_precision.py

"""A program in 32 bits can calculate a part in 64 bits, with ``jax.enable_x64``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest
from flax import nnx
from jax import lax

from jax2onnx import onnx_function
from tests.extra_tests.helpers.runtime import assert_matches_jax

_MATRIX = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]], np.float32)


@onnx_function
def _named_inverse(x: jax.Array) -> jax.Array:
    return jnp.linalg.inv(x)


def _sum_of_tangents(x: jax.Array) -> jax.Array:
    start = jnp.zeros(3)
    return lax.scan(lambda total, row: (total + jnp.tan(row), None), start, x)[0]


_PROGRAMS: dict[str, Callable[[jax.Array], Any]] = {
    "inv": lambda x: jnp.linalg.inv(x),
    "solve": lambda x: jnp.linalg.solve(x, x[0]),
    "singular values": lambda x: jnp.linalg.svd(x)[1],
    "cholesky": lambda x: jnp.linalg.cholesky(x),
    "logsumexp": lambda x: jax.nn.logsumexp(x, axis=1),
    "cumsum": lambda x: jnp.cumsum(x, axis=0),
    "cumprod": lambda x: jnp.cumprod(x, axis=0),
    "updates": lambda x: x.at[jnp.array([0, 2, 2])].add(1.0),
    "tan": lambda x: jnp.tan(x),
    "erf": lambda x: lax.erf(x),
    "digamma": lambda x: lax.digamma(x),
    "interp": lambda x: jnp.interp(x, jnp.arange(5.0), jnp.arange(5.0) ** 2),
    "integers": lambda x: x.astype(jnp.int64) * 3_000_000_000 // 7,
    "quotient": lambda x: jnp.floor_divide(x.astype(jnp.int32), 3),
    "scan": _sum_of_tangents,
    "switch": lambda x: lax.switch(
        jnp.argmin(x[0]), [lambda y: y, lambda y: -y, lambda y: jnp.tan(y)], x
    ),
    "function": lambda x: _named_inverse(x),
}


@pytest.mark.parametrize("name", _PROGRAMS)
def test_a_part_in_64_bits_is_as_accurate_as_in_jax(name: str) -> None:
    def program(x: jax.Array) -> tuple[Any, jax.Array]:
        with jax.enable_x64(True):
            result = _PROGRAMS[name](x.astype(jnp.float64))
        return result, jnp.tan(x)

    model = assert_matches_jax(program, _MATRIX, rtol=1e-12, atol=1e-12)
    types = [value.type.tensor_type.elem_type for value in model.graph.output]
    assert types[1] == onnx.TensorProto.FLOAT


_PARTS: dict[str, Callable[[jax.Array], jax.Array]] = {
    "logsumexp": lambda x: jax.nn.logsumexp(x, axis=1),
    "max": lambda x: jnp.max(x / 3, axis=0),
    "with float32": lambda x: jnp.where(x > 1, x / 3, _MATRIX),
    "of int32": lambda x: jnp.sum(x.astype(jnp.int32), axis=0) * 3_000_000_000 / x[0],
}
_TRANSFORMATIONS: dict[str, Callable[[Callable[..., Any]], Callable[..., Any]]] = {
    "vmap of jit": lambda part: jax.vmap(jax.jit(part)),
    "vmap of checkpoint": lambda part: jax.vmap(jax.checkpoint(part)),
    "vmap of cond": lambda part: jax.vmap(
        lambda x: lax.cond(x[0, 0] > 4, part, lambda y: -part(y), x)
    ),
    "vmap of scan": lambda part: jax.vmap(
        lambda x: lax.scan(lambda carry, y: (carry, part(y)), 0, x[None])[1]
    ),
}


@pytest.mark.parametrize("name", _PARTS)
@pytest.mark.parametrize("transformation", _TRANSFORMATIONS)
def test_a_part_keeps_64_bits_if_jax_records_it_twice(
    transformation: str, name: str
) -> None:
    def part(x: jax.Array) -> jax.Array:
        with jax.enable_x64(True):
            return _PARTS[name](x.astype(jnp.float64))

    program = _TRANSFORMATIONS[transformation](part)
    model = assert_matches_jax(program, np.stack([_MATRIX, 1.5 * _MATRIX]))
    (output,) = model.graph.output
    assert output.type.tensor_type.elem_type == onnx.TensorProto.DOUBLE


def test_the_derivative_of_a_part_keeps_64_bits() -> None:
    @jax.jit
    def part(x: jax.Array) -> jax.Array:
        with jax.enable_x64(True):
            return jnp.where(x > 1, x.astype(jnp.float64) ** 3 / 7, _MATRIX)

    model = assert_matches_jax(lambda x: jax.jvp(part, (x,), (x,))[1], _MATRIX)
    (output,) = model.graph.output
    assert output.type.tensor_type.elem_type == onnx.TensorProto.DOUBLE


_USES: dict[str, Callable[[jax.Array], Any]] = {
    "einsum": lambda y: jnp.einsum("ij,kj->ik", y, y),
    "tanh": lambda y: jnp.tanh(y),
    "max": lambda y: jnp.max(y, axis=0),
    "softmax": lambda y: jax.nn.softmax(y),
    "with float32": lambda y: jnp.where(y > 1, y, _MATRIX),
    "table": lambda y: jnp.interp(_MATRIX, y[0, ::-1], y[1]),
    "size of the result": lambda y: jnp.arange(10 * y[0, 0]),
    "nnx.Linear": nnx.Linear(3, 2, rngs=nnx.Rngs(0)),
    "eqx.LayerNorm": jax.vmap(eqx.nn.LayerNorm(3)),
    "eqx.RMSNorm": jax.vmap(eqx.nn.RMSNorm(3)),
}


@pytest.mark.parametrize("name", _USES)
def test_jax_decides_if_a_result_of_the_part_keeps_64_bits(name: str) -> None:
    def program(x: jax.Array) -> Any:
        with jax.enable_x64(True):
            result = x.astype(jnp.float64) / 3
        return _USES[name](result)

    assert_matches_jax(program, _MATRIX)


def test_integers_of_the_part_keep_64_bits() -> None:
    def program(x: jax.Array) -> jax.Array:
        with jax.enable_x64(True):
            result = x.astype(jnp.int64) * 3_000_000_000
        return jnp.stack([result, result])

    assert_matches_jax(program, _MATRIX)


def test_weights_in_64_bits_do_not_change_the_operators() -> None:
    with jax.enable_x64(True):
        layer = nnx.Linear(3, 2, param_dtype=jnp.float64, rngs=nnx.Rngs(0))
    model = assert_matches_jax(layer, _MATRIX)
    assert [node.op_type for node in model.graph.node] == ["Cast", "Cast", "Gemm"]
