# tests/extra_tests/test_matrix_decompositions.py

"""QR, singular values and symmetric eigenvalues for matrices of any size.

Singular vectors and eigenvectors are unique only up to their signs. These tests
check the properties that define them instead of the numbers of JAX.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
import onnxruntime as ort
import pytest

from jax2onnx import to_onnx
from tests.extra_tests.helpers.runtime import assert_matches_jax, model_nodes, run_onnx

_RNG: np.random.Generator = np.random.default_rng(0)
_RUNTIME_VERSION: tuple[int, ...] = tuple(
    int(part) for part in ort.__version__.split(".")[:2]
)
_TOLERANCE: dict[str, Any] = {"rtol": 2e-5, "atol": 2e-5}


@pytest.fixture(autouse=True)
def _same_numbers_in_any_order() -> None:
    """Give a test the same numbers, whichever tests ran before it."""
    _RNG.bit_generator.state = np.random.default_rng(0).bit_generator.state


def _random(*shape: int) -> np.ndarray:
    return _RNG.normal(size=shape).astype(np.float32)


def _symmetric(size: int, *batch: int) -> np.ndarray:
    a = _random(*batch, size, size)
    return a + np.swapaxes(a, -1, -2)


def _export(function: Callable[..., Any], x: np.ndarray) -> list[np.ndarray]:
    results = run_onnx(to_onnx(function, [x]), [x])
    for got, want in zip(results, jax.tree.leaves(function(x)), strict=True):
        assert (got.dtype, got.shape) == (want.dtype, want.shape)
    return [np.asarray(result, np.float64) for result in results]


def _check_orthogonal(columns: np.ndarray, atol: float) -> None:
    products = np.swapaxes(columns, -1, -2) @ columns
    identity = np.broadcast_to(np.eye(columns.shape[-1]), products.shape)
    np.testing.assert_allclose(products, identity, atol=atol)


def _check_svd(x: np.ndarray, full_matrices: bool) -> None:
    u, s, vt = _export(lambda a: jnp.linalg.svd(a, full_matrices=full_matrices), x)
    epsilon = 20 * float(np.finfo(x.dtype).eps)
    x = x.astype(np.float64)
    wanted = np.linalg.svd(x, compute_uv=False)
    _check_orthogonal(u, epsilon)
    _check_orthogonal(np.swapaxes(vt, -1, -2), epsilon)
    size = s.shape[-1]
    rebuilt = (u[..., :size] * s[..., None, :]) @ vt[..., :size, :]
    atol = epsilon * float(np.max(wanted, initial=0))
    np.testing.assert_allclose(s, wanted, rtol=0, atol=atol)
    np.testing.assert_allclose(rebuilt, x, rtol=0, atol=atol)


def _check_eigh(x: np.ndarray, lower: bool) -> None:
    # The function must read only one triangle.
    triangle = np.tril(x) if lower else np.triu(x)
    values, vectors = _export(
        lambda a: jnp.linalg.eigh(
            a, UPLO="L" if lower else "U", symmetrize_input=False
        ),
        triangle,
    )
    epsilon = 20 * float(np.finfo(x.dtype).eps)
    x = x.astype(np.float64)
    wanted = np.linalg.eigvalsh(x)
    _check_orthogonal(vectors, epsilon)
    atol = epsilon * float(np.max(np.abs(wanted), initial=0))
    np.testing.assert_allclose(values, wanted, rtol=0, atol=atol)
    np.testing.assert_allclose(
        x @ vectors, vectors * values[..., None, :], rtol=0, atol=atol
    )


_SHAPES: list[tuple[int, ...]] = [
    (1, 1),
    (2, 2),
    (3, 3),
    (5, 3),
    (3, 5),
    (1, 4),
    (4, 1),
    (20, 20),
    (2, 5, 4),
    (2, 3, 3, 3),
]


@pytest.mark.parametrize("full_matrices", [False, True])
@pytest.mark.parametrize("shape", _SHAPES)
def test_singular_values_and_vectors(
    shape: tuple[int, ...], full_matrices: bool
) -> None:
    _check_svd(_random(*shape), full_matrices)


@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("shape", [(1,), (2,), (3,), (8,), (21,), (4, 2), (3, 2, 2)])
def test_symmetric_eigenvalues(shape: tuple[int, ...], lower: bool) -> None:
    _check_eigh(_symmetric(*shape), lower)


@pytest.mark.parametrize("mode", ["reduced", "complete", "r", "raw"])
@pytest.mark.parametrize("shape", _SHAPES)
def test_qr_has_the_signs_of_jax(shape: tuple[int, ...], mode: str) -> None:
    assert_matches_jax(
        lambda a: jnp.linalg.qr(a, mode=mode), _random(*shape), **_TOLERANCE
    )


@pytest.mark.parametrize(
    "matrix",
    [
        np.zeros((3, 3)),
        np.eye(4),
        np.ones((4, 4)),
        np.diag([3, 3, 1, 1, 0]),
        np.outer([1, 2, 3], [1, 2, 3]),
        [[0, 1], [1, 0]],
        1e25 * np.eye(3)[::-1],
        1e-30 * (np.ones((3, 3)) + np.eye(3)),
        np.diag(np.logspace(0, -7, 5)),
    ],
    ids=[
        "zeros",
        "identity",
        "ones",
        "repeated values",
        "rank one",
        "exchange",
        "large",
        "small",
        "graded",
    ],
)
def test_special_matrices(matrix: Any) -> None:
    array = np.asarray(matrix, np.float32)
    _check_svd(array, full_matrices=True)
    _check_svd(array[:, :-1], full_matrices=True)
    _check_eigh(array, lower=True)


@pytest.mark.parametrize("tiny", [1e-20, 1e-22, 1e-35])
@pytest.mark.parametrize("rows", [4, 12])
def test_squares_of_tiny_numbers_do_not_vanish(rows: int, tiny: float) -> None:
    matrix = np.zeros((rows, 3), np.float32)
    matrix[:4] = [[1, 1, 1], [0, tiny, tiny], [0, tiny, 2 * tiny], [0, 0, tiny]]
    _check_svd(matrix, full_matrices=False)
    q, r = _export(lambda a: jnp.linalg.qr(a), matrix)
    _check_orthogonal(q, 2e-6)
    np.testing.assert_allclose(r, jnp.linalg.qr(matrix)[1], rtol=1e-5)


@pytest.mark.parametrize("position", [(0, 0), (2, 1), (1, 2)])
def test_a_matrix_with_nan(position: tuple[int, int]) -> None:
    matrix = _symmetric(3)
    matrix[position] = np.nan
    for function in (
        lambda a: jnp.linalg.svd(a),
        lambda a: jnp.linalg.svdvals(a),
        lambda a: jnp.linalg.eigh(a),
        lambda a: jnp.linalg.qr(a, mode="r"),
    ):
        wanted = [np.isnan(leaf) for leaf in jax.tree.leaves(function(matrix))]
        for got, want in zip(_export(function, matrix), wanted, strict=True):
            # More entries than in JAX can be NaN, but no wrong number appears.
            assert np.isnan(got[want]).all()
            assert np.isnan(got).any() == want.any()


def test_the_loop_ends_for_infinite_entries() -> None:
    # JAX does not return for this matrix.
    matrix = np.diag([1, np.inf, 3]).astype(np.float32)
    model = to_onnx(lambda a: jnp.linalg.svdvals(a), [matrix])
    assert np.isnan(run_onnx(model, [matrix])[0]).all()


@pytest.mark.parametrize(
    "function",
    [
        lambda a: jnp.linalg.svdvals(a),
        lambda a: jnp.linalg.eigvalsh(a @ a.T),
        lambda a: jnp.linalg.pinv(a),
        lambda a: jnp.linalg.lstsq(a, a[:, :2])[0],
        lambda a: jnp.linalg.matrix_rank(a[:, :2] @ a[:2]),
        lambda a: jnp.linalg.cond(a),
        lambda a: jnp.linalg.norm(a, 2),
        lambda a: jnp.linalg.norm(a, "nuc"),
        lambda a: jsl.polar(a, side="right" if len(a) >= len(a.T) else "left")[0],
        lambda a: jnp.abs(jnp.linalg.svd(a @ a.T, hermitian=True)[0]),
        lambda a: jax.vmap(jnp.linalg.svdvals)(jnp.stack([a, 2 * a])),
        lambda a: jax.lax.scan(
            lambda c, _: (c / 2, jnp.linalg.eigvalsh(c)), a @ a.T, length=3
        ),
    ],
    ids=[
        "svdvals",
        "eigvalsh",
        "pinv",
        "lstsq",
        "matrix_rank",
        "cond",
        "spectral norm",
        "nuclear norm",
        "polar",
        "hermitian svd",
        "vmap",
        "scan",
    ],
)
@pytest.mark.parametrize("shape", [(5, 4), (4, 5)], ids=["tall", "wide"])
def test_functions_built_on_the_decompositions(
    function: Callable[..., Any], shape: tuple[int, int]
) -> None:
    # The singular values 5, 4, 3 and 2 are easy to tell apart.
    u, _, vt = np.linalg.svd(_random(*shape), full_matrices=False)
    matrix = (u * np.arange(5, 1, -1)) @ vt
    assert_matches_jax(function, matrix.astype(np.float32), rtol=5e-5, atol=5e-5)


@pytest.mark.parametrize(
    "loss",
    [
        lambda a: jnp.linalg.svdvals(a).sum(),
        lambda a: (jnp.linalg.eigvalsh(a @ a.T) ** 2).sum(),
        lambda a: jnp.linalg.qr(a)[1].sum(),
        lambda a: jnp.linalg.pinv(a).sum(),
    ],
    ids=["svdvals", "eigvalsh", "qr", "pinv"],
)
def test_derivatives(loss: Callable[..., Any]) -> None:
    matrix = np.eye(4, 3, dtype=np.float32) * [1, 2, 3] + _random(4, 3) / 10
    assert_matches_jax(jax.grad(loss), matrix.astype(np.float32), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "function",
    [
        lambda a: jnp.linalg.svdvals(a),
        lambda a: jnp.linalg.eigvalsh(a @ jnp.swapaxes(a, -1, -2)),
        lambda a: jnp.linalg.qr(a),
    ],
    ids=["svdvals", "eigvalsh", "qr"],
)
def test_symbolic_batches(function: Callable[..., Any]) -> None:
    model = assert_matches_jax(
        function, _random(2, 4, 3), specs=[("B", 4, 3)], **_TOLERANCE
    )
    for size in (1, 5):
        batch = _random(size, 4, 3)
        wanted = jax.tree.leaves(function(jnp.asarray(batch)))
        for got, want in zip(run_onnx(model, [batch]), wanted, strict=True):
            np.testing.assert_allclose(got, want, **_TOLERANCE)


@pytest.mark.parametrize(
    "function",
    [
        lambda a: jnp.linalg.svd(a),
        lambda a: jnp.linalg.svd(a, full_matrices=False),
        lambda a: jnp.linalg.qr(a),
        lambda a: jnp.linalg.svdvals(a),
    ],
    ids=["svd", "reduced svd", "qr", "svdvals"],
)
@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0), (0, 3, 2)])
def test_empty_arrays(function: Callable[..., Any], shape: tuple[int, ...]) -> None:
    if len(shape) > 2 and _RUNTIME_VERSION < (1, 31):
        pytest.skip("TopK ends the process for an empty batch")
    _export(function, np.zeros(shape, np.float32))


def test_a_range_of_eigenvalues() -> None:
    # JAX supports this only on TPUs.
    matrix = _symmetric(5)
    vectors, values = run_onnx(
        to_onnx(
            lambda a: jax.lax.linalg.eigh(a, subset_by_index=(1, 3)),
            [matrix],
        ),
        [matrix],
    )
    np.testing.assert_allclose(values, np.linalg.eigvalsh(matrix)[1:3], **_TOLERANCE)
    np.testing.assert_allclose(matrix @ vectors, vectors * values, **_TOLERANCE)


def test_the_graph_does_not_grow_with_the_matrix() -> None:
    for function in (
        lambda a: jnp.linalg.svd(a),
        lambda a: jnp.linalg.eigh(a),
        lambda a: jnp.linalg.qr(a),
    ):
        small, large = (
            len(list(model_nodes(to_onnx(function, [(size, size)]))))
            for size in (4, 64)
        )
        assert small == large < 400


@pytest.mark.parametrize(
    "function",
    [
        lambda a: jnp.linalg.svdvals(a),
        lambda a: jnp.linalg.eigvalsh(a),
        lambda a: jnp.linalg.qr(a)[1].real,
    ],
    ids=["svdvals", "eigvalsh", "qr"],
)
def test_complex_matrices_are_rejected(function: Callable[..., Any]) -> None:
    with pytest.raises(NotImplementedError, match="complex numbers"):
        to_onnx(function, [np.eye(3, dtype=np.complex64)])


@pytest.mark.parametrize(
    ("function", "shape"),
    [
        (lambda a: jnp.linalg.inv(a), ("N", "N")),
        (lambda a: jnp.linalg.qr(a), ("N", 3)),
        (lambda a: jnp.linalg.svdvals(a), ("N", 3)),
        (lambda a: jnp.linalg.eigvalsh(a), ("N", "N")),
    ],
    ids=["inv", "qr", "svdvals", "eigvalsh"],
)
def test_symbolic_matrix_sizes_are_rejected(
    function: Callable[..., Any], shape: tuple[Any, ...]
) -> None:
    with pytest.raises(NotImplementedError, match="known during the export"):
        to_onnx(function, [shape])


def test_float64() -> None:
    with jax.enable_x64(True):
        matrix = _random(6, 4).astype(np.float64)
        _check_svd(matrix, full_matrices=True)
        _check_eigh(matrix @ matrix.T, lower=True)
        assert_matches_jax(lambda a: jnp.linalg.qr(a), matrix, rtol=1e-12, atol=1e-13)
