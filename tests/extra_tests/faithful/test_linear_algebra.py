# tests/extra_tests/faithful/test_linear_algebra.py

"""Solving linear systems gives the results of JAX."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import jax.scipy.sparse.linalg as iterative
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


@pytest.mark.parametrize("name", ["cg", "gmres", "bicgstab"])
def test_iterative_solvers_match_jax(name: str) -> None:
    matrix = _MATRIX @ _MATRIX.T

    def solve(a: jax.Array, b: jax.Array) -> Any:
        """Two systems at once, which JAX solves as a tree of arrays."""
        systems = {"dense": b, "diagonal": 2 * b}
        solution, _ = getattr(iterative, name)(
            lambda x: {"dense": a @ x["dense"], "diagonal": 3 * x["diagonal"]},
            systems,
            tol=1e-6,
        )
        return solution

    assert_matches_jax(solve, matrix, _VECTOR, rtol=1e-3, atol=1e-3)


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


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_eigenvalues_of_general_matrices(dtype: str) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 2, 2))
    if dtype.startswith("complex"):
        x = x + 1j * rng.normal(size=x.shape)
    x[0], x[1] = [[0, -1], [2, 0.5]], [[2, 1], [1, 3]]
    x[2, 0, 1] = x[3, 1, 0] = 0
    x[4] = np.eye(2)
    with jax.enable_x64(dtype in ("float64", "complex128")):
        assert_matches_jax(lambda x: jnp.linalg.eigvals(x), x.astype(dtype))
        assert_matches_jax(lambda x: jnp.linalg.eig(x), x[:, :1, :1].astype(dtype))


def test_determinant_of_integers() -> None:
    matrix = np.asarray([[1, 2], [3, 4]], dtype=np.int32)
    assert_matches_jax(lambda x: jnp.linalg.det(x), matrix)


def test_schur_form_with_complex_eigenvalues() -> None:
    matrix = np.asarray([[0, 3, 3], [0, 1, 2], [2, 0, 1]], dtype=np.float32)
    assert_matches_jax(
        lambda t, z: jax.scipy.linalg.rsf2csf(t, z), *jax.scipy.linalg.schur(matrix)
    )


def test_complex_ranges() -> None:
    x = np.ones(3, dtype=np.float32)
    assert_matches_jax(lambda x: jnp.arange(3, dtype=jnp.complex64) * x, x)
    assert_matches_jax(lambda x: jax.scipy.fft.dctn(x[None]), x)
