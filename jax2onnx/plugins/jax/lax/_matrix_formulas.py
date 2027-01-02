# jax2onnx/plugins/jax/lax/_matrix_formulas.py

"""Matrix decompositions as loops over the columns.

``lower_formula`` exports these formulas. The number of nodes does not depend on
the size of the matrix. Leading axes are batch axes, and one step treats all
matrices of a batch.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._positions import with_valid_positions


def lower_formula(
    ctx: LoweringContextProtocol,
    eqn: JaxprEqn,
    formula: Callable[..., Any],
    **params: Any,
) -> None:
    """Lower ``eqn`` as ``formula``, which only reads and writes valid positions."""
    with with_valid_positions():
        lower_decomposition(ctx, eqn, formula, **params)


def _entry(x: jax.Array, position: jax.Array, axis: int) -> jax.Array:
    """Read ``x`` at a position of shape (1,) that is always valid. Drops the axis."""
    axis %= x.ndim
    numbers = lax.GatherDimensionNumbers(
        offset_dims=tuple(range(x.ndim - 1)),
        collapsed_slice_dims=(axis,),
        start_index_map=(axis,),
    )
    sizes = (*x.shape[:axis], 1, *x.shape[axis + 1 :])
    return lax.gather(x, position, numbers, sizes, mode="promise_in_bounds")


def _positions(size: Any) -> jax.Array | np.ndarray:
    """Row or column numbers. For a static size, they are a constant of the model."""
    if isinstance(size, int):
        return np.arange(size, dtype=np.int32)
    return jnp.arange(size, dtype=np.int32)


def _take(x: jax.Array, order: jax.Array | np.ndarray, axis: int) -> jax.Array:
    """Reorder an axis. The positions are valid, so no nodes check them.

    ``order`` has one axis for all matrices, or batch axes like ``x``.
    """
    if order.ndim > 1:
        return jax.vmap(lambda x, order: _take(x, order, axis))(x, order)
    axis %= x.ndim
    others = tuple(dim for dim in range(x.ndim) if dim != axis)
    numbers = lax.GatherDimensionNumbers(others, (axis,), (axis,))
    sizes = (*x.shape[:axis], 1, *x.shape[axis + 1 :])
    return lax.gather(x, order[:, None], numbers, sizes, mode="promise_in_bounds")


def _require_size(x: jax.Array) -> None:
    if not all(isinstance(size, int) for size in x.shape[-2:]):
        raise NotImplementedError(
            "This matrix function needs a matrix size that is known during the "
            f"export, but the matrix has the shape {x.shape}. Only batch axes can "
            "be symbolic."
        )


def lu(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Gaussian elimination with partial pivoting, like LAPACK's ``getf2``."""
    _require_size(x)
    *batch, m, n = x.shape
    rows = _positions(m)
    if min(m, n) == 0:
        order = jnp.broadcast_to(rows, (*batch, m))
        return x, jnp.zeros((*batch, 0), jnp.int32), order.astype(jnp.int32)
    # The row numbers travel along as a last column that no step eliminates.
    columns: np.ndarray = np.append(np.arange(n, dtype=np.int32), np.int32(-1))
    numbers = jnp.broadcast_to(rows[:, None], (*batch, m, 1))

    def eliminate(a: jax.Array, k: jax.Array) -> tuple[jax.Array, jax.Array]:
        size = jnp.where(rows >= k, jnp.abs(_entry(a, k, -1)), -1)
        # The ArgMax of ONNX Runtime can skip NaN. The pivot must not be a row above k.
        pivot = jnp.argmax(size, axis=-1, keepdims=True).astype(rows.dtype)
        pivot = jnp.maximum(pivot, k)
        # Exchange the rows k and pivot.
        source = jnp.where(rows == k, pivot, jnp.where(rows == pivot, k, rows))
        a = _take(a, source, -2)

        row, column = _entry(a, k, -2), _entry(a, k, -1)
        diagonal = _entry(row, k, -1)[..., None]
        # A column of zeros stays as it is.
        is_below = rows > k
        is_divided = is_below & (diagonal != 0)
        column = jnp.where(is_divided, column / diagonal, column)[..., None]
        a = jnp.where(columns == k, column, a)
        # NaN must not reach the finished entries and the row numbers.
        is_rest = is_below[:, None] & (columns > k)
        a = jnp.where(is_rest, a - column * row[..., None, :], a)
        return a, pivot[..., 0]

    a = jnp.concatenate([x, numbers.astype(x.dtype)], axis=-1)
    a, pivots = lax.scan(eliminate, a, _positions(min(m, n))[:, None])
    order = a[..., n].real.astype(jnp.int32)
    return a[..., :n], jnp.moveaxis(pivots, 0, -1).astype(jnp.int32), order


def triangular_solve(
    a: jax.Array,
    b: jax.Array,
    *,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    conjugate_a: bool,
    unit_diagonal: bool,
) -> jax.Array:
    """Solve ``a @ x = b``, or ``x @ a = b``, one row of ``x`` per step."""
    if conjugate_a:
        a = jnp.conj(a)
    if not left_side:
        b = jnp.swapaxes(b, -1, -2)
        transpose_a = not transpose_a
    if transpose_a:
        a = jnp.swapaxes(a, -1, -2)
        lower = not lower
    columns = _positions(a.shape[-1])
    if not columns.size:
        return b

    def solve_row(x: jax.Array, k: jax.Array) -> tuple[jax.Array, None]:
        row = _entry(a, k, -2)
        # The other triangle can hold anything, for example the factor U.
        is_solved = columns < k if lower else columns > k
        known = jnp.where(is_solved, row, 0)[..., None, :] @ x
        solution = _entry(b, k, -2)[..., None, :] - known
        if not unit_diagonal:
            solution = solution / _entry(row, k, -1)[..., None, None]
        return jnp.where(columns[:, None] == k, solution, x), None

    steps = columns if lower else columns[::-1]
    x, _ = lax.scan(solve_row, jnp.zeros_like(b), steps[:, None])
    return x if left_side else jnp.swapaxes(x, -1, -2)


def cholesky(x: jax.Array) -> jax.Array:
    """Find the lower factor, one column per step.

    Like JAX, read only the lower triangle, and return NaN for a matrix that is
    not positive definite.
    """
    columns = _positions(x.shape[-1])
    if not columns.size:
        return x

    def find_column(factor: jax.Array, k: jax.Array) -> tuple[jax.Array, jax.Array]:
        # Columns that are not found yet are zero.
        row = jnp.conj(_entry(factor, k, -2))
        column = _entry(x, k, -1) - (factor @ row[..., None])[..., 0]
        square = _entry(column, k, -1)[..., None].real
        column = jnp.where(columns >= k, column / jnp.sqrt(square), 0)
        return jnp.where(columns == k, column[..., None], factor), square[..., 0]

    factor, squares = lax.scan(find_column, jnp.zeros_like(x), columns[:, None])
    is_indefinite = jnp.any(squares <= 0, axis=0)[..., None, None]
    return jnp.where(is_indefinite, jnp.nan, factor)


def _identity(x: jax.Array, rows: int, columns: int) -> jax.Array:
    """An identity matrix for every matrix of the batch ``x``."""
    # The comparison stays in the model. A stored matrix would make a large file.
    is_diagonal = jnp.equal(_positions(rows)[:, None], _positions(columns))
    return jnp.broadcast_to(is_diagonal.astype(x.dtype), (*x.shape[:-2], rows, columns))


def _transpose(x: jax.Array) -> jax.Array:
    return jnp.swapaxes(x, -1, -2)


def _divide_by_largest(
    x: jax.Array, axis: int | tuple[int, int]
) -> tuple[jax.Array, jax.Array]:
    """Keep the squares of the entries in the range of the type."""
    largest = jnp.max(jnp.abs(x), axis=axis, keepdims=True)
    # A matrix with NaN stays as it is, so that NaN reaches the entries as in JAX.
    largest = jnp.where(largest > 0, largest, 1)
    return x / largest, largest


def _reflect(x: jax.Array, v: jax.Array, tau: jax.Array) -> jax.Array:
    """Multiply ``x`` from the left by ``I - tau * v @ v^T``."""
    return x - tau[..., None, None] * v[..., None] * (v[..., None, :] @ x)


def _find_reflection(
    column: jax.Array, k: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Find what clears ``column`` below row ``k``, like LAPACK's ``larfg``.

    Returns the entry in row ``k``, the entries below it, whether these are zero
    already, and the new entry in row ``k`` otherwise. All of them are divided by
    the last result, the largest size, because squares of tiny numbers would vanish.
    """
    rows = _positions(column.shape[-1])
    column = jnp.where(rows >= k, column, 0)
    column, largest = _divide_by_largest(column, axis=-1)
    first = _entry(column, k, -1)
    below = jnp.where(rows > k, column, 0)
    rest = jnp.sum(below * below, axis=-1)
    # The sign avoids the difference of two close numbers.
    size = jnp.sqrt(first * first + rest)
    size = jnp.where(first < 0, size, -size)
    return first, below, rest == 0, size, largest[..., 0]


def _stored_reflection(
    column: jax.Array, k: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The vector and the factor of a reflection, and ``column`` as LAPACK stores it."""
    rows = _positions(column.shape[-1])
    first, below, is_done, size, largest = _find_reflection(column, k)
    remaining = jnp.where(is_done, first, size) * largest
    tau = jnp.where(is_done, 0, (size - first) / size)
    v = below / jnp.where(is_done, 1, first - size)[..., None]
    v = jnp.where(rows == k, 1, v)
    stored = jnp.where(rows == k, remaining[..., None], column)
    return v, tau, jnp.where(rows > k, v, stored)[..., None]


def _triangularize(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Find the reflections of LAPACK's ``geqrf`` and store them as it does."""
    m, n = x.shape[-2:]
    columns = _positions(n)

    def reflect(a: jax.Array, k: jax.Array) -> tuple[jax.Array, jax.Array]:
        v, tau, stored = _stored_reflection(_entry(a, k, -1), k)
        a = jnp.where(columns > k, _reflect(a, v, tau), a)
        return jnp.where(columns == k, stored, a), tau

    a, taus = lax.scan(reflect, x, _positions(min(m, n))[:, None])
    return a, jnp.moveaxis(taus, 0, -1)


def geqrf(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The factors of ``x`` as LAPACK stores them, with ``Q`` as reflections."""
    _require_size(x)
    if not min(x.shape[-2:]):
        return x, jnp.zeros((*x.shape[:-2], 0), x.dtype)
    return _triangularize(x)


def hessenberg(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Clear ``x`` below its second diagonal with reflections, like ``gehrd``."""
    _require_size(x)
    n = x.shape[-1]
    if n < 2:
        return x, jnp.zeros((*x.shape[:-2], 0), x.dtype)
    columns = _positions(n)

    def reflect(a: jax.Array, k: jax.Array) -> tuple[jax.Array, jax.Array]:
        v, tau, stored = _stored_reflection(_entry(a, k, -1), k + 1)
        # The same reflection from both sides keeps the eigenvalues.
        a = jnp.where(columns > k, _reflect(a, v, tau), a)
        a = _transpose(_reflect(_transpose(a), v, tau))
        return jnp.where(columns == k, stored, a), tau

    a, taus = lax.scan(reflect, x, _positions(n - 1)[:, None])
    return a, jnp.moveaxis(taus, 0, -1)


def tridiagonal(
    x: jax.Array, *, lower: bool
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Clear a symmetric matrix beside its three diagonals, like ``sytrd``.

    Like LAPACK, read and write only one triangle of ``x``.
    """
    _require_size(x)
    if not lower:
        # From the last entry to the first, the upper triangle is the lower one.
        flipped, *vectors = tridiagonal(jnp.flip(x, (-1, -2)), lower=True)
        d, e, taus = (jnp.flip(vector, -1) for vector in vectors)
        return jnp.flip(flipped, (-1, -2)), d, e, taus
    rows = _positions(x.shape[-1])
    is_lower = np.greater_equal(rows[:, None], rows)
    a, taus = hessenberg(jnp.where(is_lower, x, _transpose(x)))
    d = jnp.diagonal(a, axis1=-2, axis2=-1)
    e = jnp.diagonal(a, offset=-1, axis1=-2, axis2=-1)
    return jnp.where(is_lower, a, x), d, e, taus


def tridiagonal_solve(
    dl: jax.Array, d: jax.Array, du: jax.Array, b: jax.Array
) -> jax.Array:
    """Solve a system with three diagonals, like LAPACK's ``gtsv``.

    A step exchanges two neighbouring rows if this gives the larger pivot. The
    first of them then has an entry on one more diagonal.
    """
    if d.shape[-1] == 0:
        return b
    below, diagonal, above = (jnp.moveaxis(x, -1, 0)[..., None] for x in (dl, d, du))
    right = jnp.moveaxis(b, -2, 0)

    def eliminate(row: tuple[jax.Array, ...], following: tuple[jax.Array, ...]) -> Any:
        row = (row[0], row[1], jnp.zeros_like(row[1]), row[2])
        is_exchanged = jnp.abs(row[0]) < jnp.abs(following[0])
        pairs = list(zip(row, following, strict=True))
        first = [jnp.where(is_exchanged, lower, upper) for upper, lower in pairs]
        second = [jnp.where(is_exchanged, upper, lower) for upper, lower in pairs]
        factor = second[0] / first[0]
        rest = [y - factor * x for x, y in zip(first[1:], second[1:], strict=True)]
        return tuple(rest), tuple(first)

    (pivot, _, rest), rows = lax.scan(
        eliminate,
        (diagonal[0], above[0], right[0]),
        (below[1:], diagonal[1:], above[1:], right[1:]),
    )
    last = rest / pivot

    def substitute(known: tuple[jax.Array, jax.Array], row: Any) -> Any:
        pivot, beside, second, rest = row
        x = (rest - beside * known[0] - second * known[1]) / pivot
        return (x, known[0]), x

    _, x = lax.scan(substitute, (last, jnp.zeros_like(last)), rows, reverse=True)
    is_singular = (pivot == 0) | jnp.any(rows[0] == 0, axis=0)
    x = jnp.concatenate([x, last[None]])
    return jnp.moveaxis(jnp.where(is_singular, jnp.nan, x), 0, -2)


def permutation(pivots: jax.Array, *, permutation_size: int) -> jax.Array:
    """The order of the rows after all exchanges of a factorization."""
    rows = _positions(permutation_size)
    order = jnp.broadcast_to(rows, (*pivots.shape[:-1], permutation_size))
    steps = _positions(pivots.shape[-1])
    if not steps.size:
        return order.astype(jnp.int32)

    def exchange(order: jax.Array, step: Any) -> tuple[jax.Array, None]:
        k, pivot = step[0], step[1][..., None]
        other = jnp.where(rows == pivot, k, rows)
        return _take(order, jnp.where(rows == k, pivot, other), -1), None

    steps = (steps, jnp.moveaxis(pivots.astype(rows.dtype), -1, 0))
    return lax.scan(exchange, order, steps)[0].astype(jnp.int32)


def _apply_reflections(
    a: jax.Array, taus: jax.Array, x: jax.Array, *, transpose: bool
) -> jax.Array:
    """Multiply ``x`` from the left by ``Q``, the product of stored reflections."""
    _require_size(a)
    rows = _positions(a.shape[-2])
    steps = _positions(taus.shape[-1])[:, None]
    if not steps.size:
        return x

    def reflect(x: jax.Array, k: jax.Array) -> tuple[jax.Array, None]:
        v = jnp.where(rows > k, _entry(a, k, -1), 0)
        return _reflect(x, jnp.where(rows == k, 1, v), _entry(taus, k, -1)), None

    x, _ = lax.scan(reflect, x, steps if transpose else steps[::-1])
    return x


def householder_product(a: jax.Array, taus: jax.Array) -> jax.Array:
    """The first columns of ``Q``, the product of stored reflections."""
    q = _identity(a, *a.shape[-2:])
    return _apply_reflections(a, taus, q, transpose=False)


def ormqr(
    a: jax.Array, taus: jax.Array, x: jax.Array, *, left: bool, transpose: bool
) -> jax.Array:
    """Multiply ``x`` by ``Q`` or its transpose from one side."""
    if left:
        return _apply_reflections(a, taus, x, transpose=transpose)
    x = _apply_reflections(a, taus, _transpose(x), transpose=not transpose)
    return _transpose(x)


def _factor(x: jax.Array, size: int) -> tuple[jax.Array, jax.Array]:
    """The first ``size`` columns of ``Q`` and rows of ``R``, with LAPACK's signs.

    The entries of ``R`` below the diagonal have no meaning.
    """
    m, n = x.shape[-2:]
    if m > 2 * size:
        # The complete Q would be much larger than the result.
        a, taus = _triangularize(x)
        q = _apply_reflections(a, taus, _identity(x, m, size), transpose=False)
        return q, a[..., :size, :]
    rows = _positions(m)

    def reflect(a: jax.Array, k: jax.Array) -> tuple[jax.Array, None]:
        first, below, is_done, size, _ = _find_reflection(_entry(a, k, -1), k)
        v = jnp.where(rows == k, (first - size)[..., None], below)
        factor = jnp.where(is_done, 0, 1 / (size * (first - size)))
        return _reflect(a, v, -factor), None

    # The reflections that turn x into R turn the identity into the transpose of Q.
    a = jnp.concatenate([x, _identity(x, m, m)], axis=-1)
    a, _ = lax.scan(reflect, a, _positions(min(m, n))[:, None])
    a = a[..., :size, :]
    return _transpose(a[..., n:]), a[..., :n]


def qr(x: jax.Array, *, full_matrices: bool) -> tuple[jax.Array, jax.Array]:
    """Householder factorization with the signs of LAPACK."""
    _require_size(x)
    m, n = x.shape[-2:]
    size = m if full_matrices else min(m, n)
    if not min(m, n):
        return _identity(x, m, size), x[..., :size, :]
    q, r = _factor(x, size)
    is_upper = jnp.less_equal(_positions(size)[:, None], _positions(n))
    return q, jnp.where(is_upper, r, 0)


def _tournament(n: int) -> tuple[int, int, np.ndarray]:
    """Plan rounds in which each of ``n`` columns meets every other one.

    Column ``i`` meets column ``n // 2 + i``. The columns sit on a circle, those
    that meet at the same height. After a round, each moves on by one place. If
    ``n`` is even, the last column stays beside the circle and meets the one at
    the top. Returns ``n // 2``, the number of rounds and the order of the columns
    that prepares the next round.
    """
    half = n // 2
    circle = n - 1 + n % 2
    places = [*range(half), *range(circle - 1, circle - 1 - half, -1), half][:n]
    if n % 2 == 0:
        places[-1] = circle
    column_at = {place: column for column, place in enumerate(places)}
    order = [column_at[(p + 1) % circle if p < circle else p] for p in places]
    return half, circle, np.asarray(order)


def _orthogonalize(x: jax.Array, m: int) -> jax.Array:
    """Rotate the columns of ``x`` until they are orthogonal in the first ``m`` rows.

    This is the one-sided Jacobi method with the tolerance of LAPACK's ``gesvj``.
    One step rotates ``n // 2`` separate pairs of columns.
    """
    n = x.shape[-1]
    if n < 2:
        return x
    half, rounds, order = _tournament(n)
    epsilon = float(jnp.finfo(x.dtype).eps)
    tolerance = epsilon / 2 * float(np.sqrt(m))

    def is_unfinished(state: tuple[jax.Array, ...]) -> jax.Array:
        _, step, unchanged = state
        return (unchanged < rounds) & (step < 30 * rounds)

    def rotate(state: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        x, step, unchanged = state
        left, right = x[..., :half], x[..., half : 2 * half]
        p, q = left[..., :m, :], right[..., :m, :]
        pp, qq, pq = (jnp.sum(f, axis=-2, keepdims=True) for f in (p * p, q * q, p * q))
        # Columns shorter than the rounding errors of the longest one do not count.
        limit = tolerance * jnp.sqrt(pp) * jnp.sqrt(qq) + epsilon * epsilon
        is_oblique = jnp.abs(pq) > limit
        difference = qq - pp
        size = jnp.abs(difference) + jnp.sqrt(difference * difference + 4 * pq * pq)
        tangent = jnp.where(difference < 0, -2, 2) * pq / size
        tangent = jnp.where(is_oblique, tangent, 0)
        cosine = 1 / jnp.sqrt(1 + tangent * tangent)
        sine = tangent * cosine
        # These forms of c * p - s * q and s * p + c * q round without a bias, which
        # would add up over the steps.
        half_tangent = sine / (1 + cosine)
        parts = [
            left - sine * (right + half_tangent * left),
            right + sine * (left - half_tangent * right),
        ]
        if n % 2:
            parts.append(x[..., 2 * half :])
        x = _take(jnp.concatenate(parts, axis=-1), order, -1)
        return x, step + 1, jnp.where(jnp.any(is_oblique), 0, unchanged + 1)

    zero = jnp.zeros((), jnp.int32)
    return lax.while_loop(is_unfinished, rotate, (x, zero, zero))[0]


def svd(x: jax.Array, *, full_matrices: bool, compute_uv: bool) -> Any:
    """Singular values, and with ``compute_uv`` the factors ``U`` and ``V^T``.

    Orthogonal rotations ``V`` make the columns of ``x @ V`` orthogonal. Their
    lengths are the singular values, and their directions are the columns of ``U``.
    """
    _require_size(x)
    m, n = x.shape[-2:]
    if m < n:
        results = svd(_transpose(x), full_matrices=full_matrices, compute_uv=compute_uv)
        if not compute_uv:
            return results
        s, u, vt = results
        return s, _transpose(vt), _transpose(u)

    size = m if full_matrices else n
    if not n:
        s = jnp.zeros((*x.shape[:-2], 0), x.dtype)
        return (s, _identity(x, m, size), _identity(x, 0, 0)) if compute_uv else s
    x, largest = _divide_by_largest(x, axis=(-2, -1))
    if compute_uv:
        # The rows below x collect the rotations.
        x = jnp.concatenate([x, _identity(x, n, n)], axis=-2)
    x = _orthogonalize(x, m)
    s, order = lax.top_k(jnp.sqrt(jnp.sum(x[..., :m, :] ** 2, axis=-2)), n)
    s = s * largest[..., 0]
    if not compute_uv:
        return s
    x = _take(x, order, -1)
    x, v = x[..., :m, :], x[..., m:, :]
    v = jnp.where(jnp.isnan(s)[..., None, :], jnp.nan, v)
    # The reflections also give directions to columns of length zero and, for
    # full matrices, complete the columns to a basis.
    u, r = _factor(x, size)
    diagonal = jnp.sum(r * _identity(x, size, n), axis=-1)
    signs = jnp.where(diagonal < 0, -1, 1).astype(x.dtype)
    return s, u * signs[..., None, :], _transpose(v)


def eigh(
    x: jax.Array, *, lower: bool, subset: tuple[int, int] | None
) -> tuple[jax.Array, jax.Array]:
    """Eigenvectors and ascending eigenvalues of a symmetric matrix.

    Only the lower or the upper triangle of ``x`` is read. ``subset`` selects a
    range of the eigenvalues.
    """
    _require_size(x)
    n = x.shape[-1]
    if not n:
        return x, x[..., 0]
    rows = _positions(n)
    is_read = rows[:, None] >= rows if lower else rows[:, None] <= rows
    x = jnp.where(is_read, x, _transpose(x))
    largest = jnp.max(jnp.sum(jnp.abs(x), axis=-1, keepdims=True), -2, keepdims=True)
    largest = jnp.where(largest == 0, 1, largest)
    x = x / largest

    # A shift makes all eigenvalues positive. The rotations then turn x into V
    # times the eigenvalues. The norm of x^8 gives a close bound for the shift.
    power = x
    for _ in range(3):
        power = power @ power
    bound = jnp.sum(power * power, axis=(-2, -1), keepdims=True) ** (1 / 16)
    shift = jnp.where(bound == 0, 1, 1.5 * bound)
    v = _orthogonalize(x + shift * _identity(x, n, n), n)
    v = v / jnp.sqrt(jnp.sum(v * v, axis=-2, keepdims=True))
    values, order = lax.top_k(-jnp.sum(v * (x @ v), axis=-2), n)
    if subset is not None:
        values, order = values[..., slice(*subset)], order[..., slice(*subset)]
    return _take(v, order, -1), -values * largest[..., 0]
