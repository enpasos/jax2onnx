# tests/extra_tests/faithful/test_local_precision.py

"""A program in 32 bits can calculate a part in 64 bits, with ``jax.enable_x64``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import pytest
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
