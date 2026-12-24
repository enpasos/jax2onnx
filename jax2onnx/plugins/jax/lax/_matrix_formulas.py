# jax2onnx/plugins/jax/lax/_matrix_formulas.py

"""Matrix decompositions that take one loop step per column.

``lower_decomposition`` exports these formulas. The number of nodes does not
depend on the size of the matrix. Leading axes are batch axes, and one step
treats all matrices of a batch.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax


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


def _require_real(x: jax.Array) -> None:
    if jnp.iscomplexobj(x):
        raise NotImplementedError(
            "Linear systems and decompositions of complex matrices cannot be "
            "exported yet"
        )


def lu(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Gaussian elimination with partial pivoting, like LAPACK's ``getf2``."""
    _require_real(x)
    *batch, m, n = x.shape
    rows = jnp.arange(m)
    if min(m, n) == 0:
        order = jnp.broadcast_to(rows, (*batch, m))
        return x, jnp.zeros((*batch, 0), jnp.int32), order.astype(jnp.int32)
    # The row numbers travel along as a last column that no step eliminates.
    columns = jnp.append(jnp.arange(n), -1)
    numbers = jnp.broadcast_to(rows[:, None], (*batch, m, 1))

    def eliminate(a: jax.Array, k: jax.Array) -> tuple[jax.Array, jax.Array]:
        size = jnp.where(rows >= k, jnp.abs(_entry(a, k, -1)), -1)
        pivot = jnp.argmax(size, axis=-1, keepdims=True).astype(rows.dtype)
        # Exchange the rows k and pivot.
        source = jnp.where(rows == k, pivot, jnp.where(rows == pivot, k, rows))
        a = jnp.take_along_axis(a, source[..., None], -2, mode="promise_in_bounds")

        row, column = _entry(a, k, -2), _entry(a, k, -1)
        diagonal = _entry(row, k, -1)[..., None]
        # A column of zeros stays as it is.
        factor = jnp.where(diagonal == 0, column, column / diagonal)
        factor = jnp.where(rows > k, factor, 0)[..., None]
        row = jnp.where(columns > k, row, 0)[..., None, :]
        return (
            jnp.where((rows[:, None] > k) & (columns == k), factor, a - factor * row),
            pivot[..., 0],
        )

    a = jnp.concatenate([x, numbers.astype(x.dtype)], axis=-1)
    a, pivots = lax.scan(eliminate, a, jnp.arange(min(m, n))[:, None])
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
    _require_real(a)
    if conjugate_a:
        a = jnp.conj(a)
    if not left_side:
        b = jnp.swapaxes(b, -1, -2)
        transpose_a = not transpose_a
    if transpose_a:
        a = jnp.swapaxes(a, -1, -2)
        lower = not lower
    rows = jnp.arange(a.shape[-1])[:, None]
    if not rows.size:
        return b
    # The other triangle can hold anything, for example the factor U.
    a = jnp.tril(a) if lower else jnp.triu(a)

    def solve_row(x: jax.Array, k: jax.Array) -> tuple[jax.Array, None]:
        coefficients = _entry(a, k, -2)[..., None, :]
        # Rows of x that are not solved yet are zero.
        row = _entry(b, k, -2)[..., None, :] - coefficients @ x
        if not unit_diagonal:
            row = row / _entry(coefficients, k, -1)[..., None]
        return jnp.where(rows == k, row, x), None

    x, _ = lax.scan(solve_row, jnp.zeros_like(b), rows if lower else rows[::-1])
    return x if left_side else jnp.swapaxes(x, -1, -2)


def cholesky(x: jax.Array) -> jax.Array:
    """Find the lower factor, one column per step.

    Like JAX, read only the lower triangle, and return NaN for a matrix that is
    not positive definite.
    """
    _require_real(x)
    columns = jnp.arange(x.shape[-1])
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
    positive = jnp.all(squares > 0, axis=0)[..., None, None]
    return jnp.where(positive, factor, jnp.nan)
