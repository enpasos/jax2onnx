# jax2onnx/plugins/jax/lax/_formulas.py

"""Functions expressed through more basic JAX operations.

ONNX Runtime does not compute some operators as JAX does. ``lower_decomposition``
exports the formulas below instead.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax import lax


def integer_product(
    x: jax.Array, *, axes: Sequence[int], shape: tuple[int, ...], dtype: jnp.dtype
) -> jax.Array:
    """Multiply integers along ``axes`` so that they wrap around as in JAX.

    ONNX Runtime 1.32 computes ``ReduceProd`` of integers in float64, which is
    inexact beyond 2**53 and does not wrap.
    """
    x = lax.convert_element_type(x, dtype)
    for axis in sorted(axes, reverse=True):
        rest = (*x.shape[:axis], *x.shape[axis + 1 :])
        size = x.shape[axis]
        if not isinstance(size, int):
            first = lax.full(rest, 1, x.dtype)
            entries = lax.transpose(x, (axis, *(i for i in range(x.ndim) if i != axis)))
            x, _ = lax.scan(lambda total, entry: (total * entry, None), first, entries)
            continue
        if size == 0:
            x = lax.full(rest, 1, x.dtype)
            continue
        while size > 1:
            half = size // 2
            product = lax.slice_in_dim(x, 0, half, axis=axis) * lax.slice_in_dim(
                x, half, 2 * half, axis=axis
            )
            if size % 2:
                last = lax.slice_in_dim(x, size - 1, size, axis=axis)
                product = lax.concatenate([product, last], axis)
            x, size = product, half + size % 2
        x = lax.reshape(x, rest)
    return lax.reshape(x, shape)
