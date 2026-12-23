# tests/extra_tests/faithful/test_linear_algebra.py

"""Solving linear systems gives the results of JAX."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
import pytest

from tests.extra_tests.helpers.runtime import assert_matches_jax

_RNG = np.random.default_rng(0)
_MATRIX = _RNG.normal(size=(4, 4)).astype(np.float32) + 3 * np.eye(4, dtype=np.float32)
_MATRICES = np.stack([_MATRIX, _MATRIX.T + 1, -_MATRIX])
_VECTOR = _RNG.normal(size=4).astype(np.float32)
_COLUMNS = _RNG.normal(size=(4, 2)).astype(np.float32)
_TOLERANCE = {"rtol": 2e-5, "atol": 2e-5}

_SYSTEMS: dict[str, tuple[Callable[..., Any], tuple[np.ndarray, ...]]] = {
    "inv": (jnp.linalg.inv, (_MATRIX,)),
    "inv of a batch": (jnp.linalg.inv, (_MATRICES,)),
    "solve for a vector": (jnp.linalg.solve, (_MATRIX, _VECTOR)),
    "solve for columns": (jnp.linalg.solve, (_MATRIX, _COLUMNS)),
    "det": (jnp.linalg.det, (_MATRIX,)),
    "det of a batch": (jnp.linalg.det, (_MATRICES,)),
    "slogdet of a batch": (jnp.linalg.slogdet, (_MATRICES,)),
    "negative power": (lambda a: jnp.linalg.matrix_power(a, -2), (_MATRIX,)),
    "positive definite": (
        lambda a, b: jsl.solve(a @ a.T, b, assume_a="pos"),
        (_MATRIX, _VECTOR),
    ),
    "expm": (lambda a: jsl.expm(a / 4), (_MATRIX,)),
}


@pytest.mark.parametrize("name", _SYSTEMS)
def test_linear_systems_match_jax(name: str) -> None:
    function, arrays = _SYSTEMS[name]
    assert_matches_jax(function, *arrays, **_TOLERANCE)


def test_the_batch_can_be_symbolic() -> None:
    assert_matches_jax(jnp.linalg.inv, _MATRICES, specs=[("B", 4, 4)], **_TOLERANCE)


@pytest.mark.parametrize(
    "loss",
    [
        lambda a: jnp.linalg.inv(a).sum(),
        lambda a: jnp.linalg.slogdet(a)[1],
        lambda a: (jnp.linalg.solve(a, jnp.asarray(_VECTOR)) ** 2).sum(),
    ],
    ids=["inv", "slogdet", "solve"],
)
def test_derivatives_of_linear_systems_match_jax(loss: Callable[..., Any]) -> None:
    assert_matches_jax(jax.grad(loss), _MATRIX, **_TOLERANCE)
