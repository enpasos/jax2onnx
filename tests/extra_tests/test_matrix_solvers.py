# tests/extra_tests/test_matrix_solvers.py

"""Linear systems and triangular factors agree with JAX for matrices of any size."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
import pytest

from jax2onnx import to_onnx
from jax2onnx.plugins.jax.lax import _matrix_formulas
from tests.extra_tests.helpers.runtime import assert_matches_jax, model_nodes, run_onnx

_RNG: np.random.Generator = np.random.default_rng(0)
_TOLERANCE: dict[str, Any] = {"rtol": 2e-5, "atol": 2e-5}


@pytest.fixture(autouse=True)
def _same_numbers_in_any_order() -> None:
    """Give a test the same numbers, whichever tests ran before it."""
    _RNG.bit_generator.state = np.random.default_rng(0).bit_generator.state


def _random(*shape: int) -> np.ndarray:
    return _RNG.normal(size=shape).astype(np.float32)


def _identity(size: int) -> np.ndarray:
    return np.eye(size, dtype=np.float32)


def _matrix(size: int, *batch: int) -> np.ndarray:
    """A random matrix that is easy to invert."""
    return _random(*batch, size, size) + 2 * float(np.sqrt(size)) * _identity(size)


def _positive(size: int, *batch: int) -> np.ndarray:
    a = _random(*batch, size, size)
    return a @ np.swapaxes(a, -1, -2) + _identity(size)


@pytest.mark.parametrize("size", [1, 2, 3, 4, 9, 30])
@pytest.mark.parametrize(
    "function",
    [
        lambda a, b: jnp.linalg.inv(a),
        lambda a, b: jnp.linalg.solve(a, b),
        lambda a, b: jnp.linalg.solve(a, b[:, 0]),
        lambda a, b: jsl.lu_solve(jsl.lu_factor(a), b),
        lambda a, b: jnp.linalg.cholesky(a @ a.T),
        lambda a, b: jsl.solve(a @ a.T, b, assume_a="pos"),
        lambda a, b: jnp.linalg.slogdet(a),
        lambda a, b: jnp.linalg.det(a / 10),
    ],
    ids=[
        "inv",
        "solve",
        "solve vector",
        "lu_solve",
        "cholesky",
        "positive",
        "slogdet",
        "det",
    ],
)
def test_systems_of_any_size(function: Callable[..., Any], size: int) -> None:
    assert_matches_jax(function, _matrix(size), _random(size, 2), **_TOLERANCE)


def test_the_graph_does_not_grow_with_the_matrix() -> None:
    counts = [
        len(list(model_nodes(assert_matches_jax(f, _matrix(size), **_TOLERANCE))))
        for f in (lambda a: jnp.linalg.inv(a), lambda a: jnp.linalg.cholesky(a @ a.T))
        for size in (5, 40)
    ]
    assert counts[0] == counts[1] < 300
    assert counts[2] == counts[3] < 100


@pytest.mark.parametrize(
    "shape", [(3, 3), (6, 4), (4, 6), (1, 5), (5, 1), (2, 3, 4, 4)]
)
def test_lu_factors(shape: tuple[int, ...]) -> None:
    assert_matches_jax(lambda a: jax.lax.linalg.lu(a), _random(*shape), **_TOLERANCE)


@pytest.mark.parametrize(
    "matrix",
    [
        np.zeros((3, 3)),
        [[1, 2, 3], [2, 4, 6], [1, 1, 1]],
        [[0, 1], [0, 2]],
        np.eye(4)[::-1],
    ],
    ids=["zeros", "dependent rows", "empty column", "reversed"],
)
def test_lu_of_special_matrices(matrix: Any) -> None:
    array = np.asarray(matrix, np.float32)
    assert_matches_jax(lambda a: jax.lax.linalg.lu(a), array)


def test_row_and_column_numbers_keep_32_bits() -> None:
    """With 64 bits, the model would convert numbers in every step of x64 mode."""
    with jax.enable_x64(True):
        program = str(jax.make_jaxpr(_matrix_formulas.lu)(_matrix(3)))
    assert "new_dtype=int32" in program
    assert "new_dtype=int64" not in program


@pytest.mark.parametrize("batch", [(), (3,)])
@pytest.mark.parametrize("unit_diagonal", [False, True])
@pytest.mark.parametrize("transpose_a", [False, True])
@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("left_side", [False, True])
def test_triangular_systems(
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
    batch: tuple[int, ...],
) -> None:
    # The solver must not read the entries of the other triangle.
    rows, columns = np.triu_indices(4, 1) if lower else np.tril_indices(4, -1)
    a = _matrix(4, *batch)
    a[..., rows, columns] = np.nan
    b = _random(*batch, *((4, 2) if left_side else (2, 4)))
    assert_matches_jax(
        lambda a, b: jax.lax.linalg.triangular_solve(
            a,
            b,
            left_side=left_side,
            lower=lower,
            transpose_a=transpose_a,
            unit_diagonal=unit_diagonal,
        ),
        a,
        b,
        rtol=1e-4,
        atol=1e-4,
    )


@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.parametrize(
    "function",
    [
        lambda a: jnp.linalg.inv(a),
        lambda a: jnp.linalg.solve(a, a),
        lambda a: jnp.linalg.cholesky(a @ jnp.swapaxes(a, -1, -2)),
        lambda a: jnp.linalg.slogdet(a),
    ],
    ids=["inv", "solve", "cholesky", "slogdet"],
)
def test_batches(function: Callable[..., Any], n: int) -> None:
    assert_matches_jax(function, _matrix(n, 2, 3), **_TOLERANCE)
    model = assert_matches_jax(
        function, _matrix(n, 3), specs=[("B", n, n)], **_TOLERANCE
    )
    for size in (1, 7):
        batch = _matrix(n, size)
        wanted = jax.tree.leaves(function(jnp.asarray(batch)))
        for got, want in zip(run_onnx(model, [batch]), wanted, strict=True):
            np.testing.assert_allclose(got, want, **_TOLERANCE)


@pytest.mark.parametrize("lower", [False, True], ids=["upper", "lower"])
def test_symbolic_matrix_sizes(lower: bool) -> None:
    def factor_and_solve(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
        factor = jnp.linalg.cholesky(a, upper=not lower)
        return factor, jsl.solve_triangular(factor, b, lower=lower)

    model = to_onnx(factor_and_solve, [("N", "N"), ("N", 2)])
    for size in (1, 2, 7):
        a, b = _positive(size), _random(size, 2)
        wanted = factor_and_solve(jnp.asarray(a), jnp.asarray(b))
        for got, want in zip(run_onnx(model, [a, b]), wanted, strict=True):
            np.testing.assert_allclose(got, want, **_TOLERANCE)


@pytest.mark.parametrize(
    "function",
    [
        lambda a, b: jnp.linalg.inv(a),
        lambda a, b: jnp.linalg.solve(a, b),
        lambda a, b: jnp.linalg.cholesky(a),
    ],
    ids=["inv", "solve", "cholesky"],
)
@pytest.mark.parametrize("shape", [(0, 0), (0, 3, 3)], ids=["matrix", "batch"])
def test_empty_arrays(function: Callable[..., Any], shape: tuple[int, ...]) -> None:
    columns = np.zeros((*shape[:-1], 2), np.float32)
    assert_matches_jax(function, np.zeros(shape, np.float32), columns)


@pytest.mark.parametrize(
    "function",
    [
        lambda a: jnp.linalg.inv(a),
        lambda a: jnp.linalg.solve(a, a[..., 0, :, None]),
        lambda a: jnp.linalg.slogdet(a),
        lambda a: jnp.linalg.cholesky(a @ jnp.conj(jnp.swapaxes(a, -1, -2))),
        lambda a: jsl.solve_triangular(a, a, trans="C", lower=True),
    ],
    ids=["inv", "solve", "slogdet", "cholesky", "triangular"],
)
def test_complex_matrices(function: Callable[..., Any]) -> None:
    matrix = _matrix(3, 2) + 1j * _random(2, 3, 3)
    assert_matches_jax(function, matrix.astype(np.complex64), **_TOLERANCE)


@pytest.mark.parametrize(
    "function",
    [
        lambda a, b: jax.scipy.stats.multivariate_normal.logpdf(b, b[0], a @ a.T),
        lambda a, b: jax.vmap(jnp.linalg.solve, in_axes=(None, 0))(a, b),
        lambda a, b: jax.lax.scan(
            lambda x, _: (jnp.linalg.solve(a, x), x), b[0], length=3
        ),
        lambda a, b: jax.lax.cond(
            b[0, 0] > 0, lambda: jnp.linalg.inv(a), lambda: jnp.linalg.cholesky(a @ a.T)
        ),
        lambda a, b: jnp.linalg.matrix_power(a, -2),
        lambda a, b: jnp.linalg.tensorinv(a.reshape(2, 2, 4)),
    ],
    ids=["logpdf", "vmap", "scan", "cond", "matrix_power", "tensorinv"],
)
def test_functions_built_on_the_solvers(function: Callable[..., Any]) -> None:
    assert_matches_jax(function, _matrix(4), _random(5, 4), **_TOLERANCE)


def test_cholesky_of_a_matrix_that_is_not_positive_definite() -> None:
    batch = _positive(3, 2)
    batch[1, 1, 1] = -1
    assert_matches_jax(lambda a: jax.lax.linalg.cholesky(a), batch, **_TOLERANCE)


@pytest.mark.parametrize("position", [(2, 1), (3, 3), (0, 3)])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_a_matrix_with_nan_or_infinity(value: float, position: tuple[int, int]) -> None:
    matrix = _matrix(4)
    matrix[position] = value
    for function in (
        lambda a: jnp.linalg.inv(a),
        lambda a: jnp.linalg.solve(a, jnp.arange(4.0)),
        lambda a: jnp.linalg.slogdet(a)[1],
    ):
        assert_matches_jax(function, matrix, **_TOLERANCE)


@pytest.mark.parametrize(
    "loss",
    [
        lambda a: jnp.linalg.inv(a).sum(),
        lambda a: (jnp.linalg.solve(a, jnp.arange(4.0)) ** 2).sum(),
        lambda a: jnp.linalg.cholesky(a @ a.T).sum(),
        lambda a: jnp.linalg.slogdet(a)[1],
    ],
    ids=["inv", "solve", "cholesky", "slogdet"],
)
def test_derivatives(loss: Callable[..., Any]) -> None:
    assert_matches_jax(jax.grad(loss), _matrix(4), rtol=1e-4, atol=1e-4)


def test_float64() -> None:
    with jax.enable_x64(True):
        a, b = _matrix(6).astype(np.float64), _random(6).astype(np.float64)
        assert_matches_jax(lambda a, b: jnp.linalg.solve(a, b), a, b, rtol=1e-12)
        assert_matches_jax(lambda a: jnp.linalg.cholesky(a @ a.T), a, rtol=1e-12)
