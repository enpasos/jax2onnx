# jax2onnx/plugins/jax/lax/_cum_extrema.py

"""Lower cumulative maxima and minima."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax import _formulas


def _window_extreme(
    combine: Callable[[jax.Array, jax.Array], jax.Array],
    x: jax.Array,
    *,
    axis: int,
    start: float,
    reverse: bool,
) -> jax.Array:
    """The extreme of a window that has the length of the axis and ends at each entry."""
    if x.size == 0:
        return x
    before = x.shape[axis] - 1
    window = [1] * x.ndim
    padding = [(0, 0)] * x.ndim
    window[axis] = before + 1
    padding[axis] = (0, before) if reverse else (before, 0)
    first = np.asarray(start, x.dtype)
    return lax.reduce_window(x, first, combine, window, [1] * x.ndim, padding)


def lower_cum_extrema(
    ctx: LoweringContextProtocol, eqn: JaxprEqn, *, maximum: bool
) -> None:
    """Lower ``cummax`` or ``cummin`` to ``MaxPool``, or to a loop if that cannot work."""
    (x_var,) = eqn.invars
    axis = int(eqn.params["axis"])
    dtype = np.dtype(x_var.aval.dtype)
    if jnp.issubdtype(dtype, np.floating):
        lowest, highest = -np.inf, np.inf
    else:
        lowest, highest = np.iinfo(dtype).min, np.iinfo(dtype).max
    # MaxPool needs a window of known size and has no 64-bit integers.
    pools = isinstance(x_var.aval.shape[axis], int) and dtype not in (
        np.dtype(np.int64),
        np.dtype(np.uint64),
    )
    lower_decomposition(
        ctx,
        eqn,
        partial(
            _window_extreme if pools else _formulas.accumulate,
            lax.max if maximum else lax.min,
        ),
        axis=axis,
        start=lowest if maximum else highest,
        reverse=bool(eqn.params["reverse"]),
    )
