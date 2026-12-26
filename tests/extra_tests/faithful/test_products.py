# tests/extra_tests/faithful/test_products.py

"""Products of arrays with different types, and all ways to write ``einsum``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax

_SQUARE: np.ndarray = np.asarray([[1, 2], [3, 4]])
_VALUES: dict[str, np.ndarray] = {
    "bool": np.asarray([[True, False], [True, True]]),
    "uint8": _SQUARE.astype(np.uint8),
    "int32": _SQUARE.astype(np.int32),
    "float16": _SQUARE.astype(np.float16) / 2,
    "float32": _SQUARE.astype(np.float32) / 3,
    "complex64": (_SQUARE * (1 - 2j)).astype(np.complex64),
}


@pytest.mark.parametrize("right", _VALUES)
@pytest.mark.parametrize("left", _VALUES)
def test_operands_can_differ_in_type(left: str, right: str) -> None:
    def products(a: jax.Array, b: jax.Array) -> list[jax.Array]:
        return [a @ b, jnp.vdot(a, b), jnp.tensordot(a, b, 1), jnp.dot(a, b[0])]

    assert_matches_jax(products, _VALUES[left], _VALUES[right])


@pytest.mark.parametrize("preferred", [jnp.float32, jnp.int32])
def test_result_type_of_a_mixed_product(preferred: Any) -> None:
    def product(a: jax.Array, b: jax.Array) -> jax.Array:
        return jax.lax.dot_general(
            a, b, (((1,), (0,)), ((), ())), preferred_element_type=preferred
        )

    other = "float16" if preferred is jnp.float32 else "uint8"
    assert_matches_jax(product, _VALUES["int32"], _VALUES[other])


@pytest.mark.parametrize(
    "function",
    [
        lambda x, y: jnp.einsum("ij,jk", x, y),
        lambda x, y: jnp.einsum("jb,bi", x, y),
        lambda x, y: jnp.einsum("ii", x[:, :3]),
        lambda x, y: jnp.einsum("ba", x),
        lambda x, y: jnp.einsum("i, i", x[0], y[:, 0]),
        lambda x, y: jnp.einsum("...j,jk", x, y),
        lambda x, y: jnp.einsum("...ij,...jk", x[None], y[None]),
        lambda x, y: jnp.einsum(x, [0, 1], y, [1, 2]),
        lambda x, y: jnp.einsum(x, [0, 1], y, [1, 2], [2, 0]),
        lambda x, y: jnp.einsum("ij,jk,kl", x, y, x, optimize=[(1, 2), (0, 1)]),
        lambda x, y: jnp.einsum("ij,jk,kl->il", x, y, x, optimize="greedy"),
        lambda x, y: jnp.einsum("ij,jk->ik", x, y, optimize=False),
        lambda x, y: jax.vmap(lambda v: jnp.einsum("j,jk", v, y))(x),
    ],
    ids=[
        "matrix product",
        "sorted labels",
        "trace",
        "transposition",
        "vectors",
        "one ellipsis",
        "two ellipses",
        "numbered labels",
        "numbered labels with result",
        "given order",
        "searched order",
        "no order",
        "vmap",
    ],
)
def test_einsum(function: Callable[..., jax.Array]) -> None:
    x = np.random.default_rng(0).normal(size=(3, 4)).astype(np.float32)
    assert_matches_jax(function, x, np.asarray(x.T))


@pytest.mark.parametrize(
    "shape", [(0, 3, 4), (2, 0, 4), (2, 3, 0)], ids=["batch", "rows", "contraction"]
)
@pytest.mark.parametrize(
    "function",
    [
        lambda x, y: x @ y,
        lambda x, y: x @ y.sum((0, 2)),
        lambda x, y: jnp.einsum("bij,bjk->bik", x, y),
        lambda x, y: jnp.einsum("...j,bjk", x, y),
        lambda x, y: jnp.einsum("bij,bjk->", x, y),
        lambda x, y: jnp.vecdot(x, x),
        lambda x, y: jnp.tensordot(x, y, axes=[(0, 2), (0, 1)]),
    ],
    ids=["matrix", "vector", "einsum", "ellipsis", "sum", "vecdot", "tensordot"],
)
def test_products_of_empty_arrays(
    function: Callable[..., jax.Array], shape: tuple[int, ...]
) -> None:
    x = np.zeros(shape, dtype=np.float32)
    assert_matches_jax(function, x, np.zeros((shape[0], shape[2], 5), np.float32))
