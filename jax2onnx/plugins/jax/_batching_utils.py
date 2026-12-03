# jax2onnx/plugins/jax/_batching_utils.py

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from jax import lax

from jax2onnx._compat.jax import (
    NOT_MAPPED,
    batching,
    definitely_equal_shape,
    ensure_batching_not_mapped_attr,
)

ensure_batching_not_mapped_attr()


def _batch_axis_first(ndim: int, x: Any, dim: Any) -> Any:
    """Move the mapped axis of ``x`` to the front and give ``x`` rank ``ndim``.

    NumPy broadcasting aligns the trailing axes of each sample. Once the mapped
    axis leads, an operand of lower rank therefore needs its missing axes right
    after that axis, not at the end. Unmapped operands keep their shape: their
    trailing axes already line up with the sample axes.
    """
    if dim is NOT_MAPPED:
        return x
    x = batching.bdim_at_front(x, dim, 1)
    missing = ndim - np.ndim(x)
    if missing == 0:
        return x
    return lax.expand_dims(x, tuple(range(1, 1 + missing)))


def broadcast_batcher_compat(
    prim: Any, args: Sequence[Any], dims: Sequence[Any], **params: Any
) -> Any:
    """Batch elementwise primitives that broadcast their operands like NumPy.

    Operands may differ in rank per sample, which JAX's own helper for ``lax``
    primitives does not allow. This does not preserve contraction or reduction
    axes; those primitives need operation-specific batching rules.
    """
    if len(args) <= 1:
        raise ValueError("broadcast_batcher_compat requires at least two arguments")

    shape, dim = next((x.shape, d) for x, d in zip(args, dims) if d is not NOT_MAPPED)
    if all(
        definitely_equal_shape(shape, x.shape) and d == dim
        for x, d in zip(args, dims)
        if np.ndim(x)
    ):
        out = prim.bind(*args, **params)
        return (out, (dim,) * len(out)) if prim.multiple_results else (out, dim)

    ndim = 1 + max(np.ndim(x) - (d is not NOT_MAPPED) for x, d in zip(args, dims))
    args = [_batch_axis_first(ndim, x, d) for x, d in zip(args, dims)]
    out = prim.bind(*args, **params)
    return (out, (0,) * len(out)) if prim.multiple_results else (out, 0)
