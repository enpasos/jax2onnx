# jax2onnx/plugins/jax/lax/_windows.py

"""Convolutions and window sums without the ONNX ``Conv`` operator.

ONNX Runtime has no ``Conv`` for float64 and integers. ONNX itself has no batch
groups and cannot dilate the input while the window moves in steps. These
functions gather the windows of each axis and combine them with operators that
exist for these cases.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Final

from jax import lax
import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import Primitive
from jax2onnx.plugins.jax.lax._reducers import fold

# Larger index tables are computed by the model instead of being stored in it.
_MAX_STORED_INDICES: Final[int] = 4_096


def _windows(
    x: jax.Array,
    axis: int,
    *,
    window: int,
    stride: int,
    padding: tuple[int, int],
    base_dilation: int,
    window_dilation: int,
    fill: Any = 0,
) -> jax.Array:
    """Replace ``axis`` by two axes: the windows and the elements of each window."""
    if any(padding) or base_dilation != 1:
        config = [(0, 0, 0)] * x.ndim
        config[axis] = (*padding, base_dilation - 1)
        x = lax.pad(x, jnp.asarray(fill, x.dtype), config)
    reach = (window - 1) * window_dilation + 1
    count = jax.core.max_dim((x.shape[axis] - reach) // stride + 1, 0)
    is_stored = isinstance(count, int) and count * window <= _MAX_STORED_INDICES
    starts: Any = (np.arange(count) if is_stored else jnp.arange(count)) * stride
    elements: Any = np.arange(window) * window_dilation
    return jnp.take(x, starts[:, None] + elements, axis=axis, mode="clip")


def window_sum(
    x: jax.Array,
    *,
    window_dimensions: Sequence[int],
    window_strides: Sequence[int],
    padding: Sequence[tuple[int, int]],
    base_dilation: Sequence[int],
    window_dilation: Sequence[int],
) -> jax.Array:
    """Compute ``lax.reduce_window_sum``, one axis after the other."""
    for axis, window in enumerate(window_dimensions):
        geometry = (window_strides[axis], *padding[axis], base_dilation[axis])
        if window == 1 and geometry == (1, 0, 0, 1):
            continue
        windows = _windows(
            x,
            axis,
            window=window,
            stride=window_strides[axis],
            padding=padding[axis],
            base_dilation=base_dilation[axis],
            window_dilation=window_dilation[axis],
        )
        x = jnp.sum(windows, axis=axis + 1, dtype=x.dtype)
    return x


def _all_windows(
    x: jax.Array,
    fill: Any,
    *,
    window_dimensions: Sequence[int],
    window_strides: Sequence[int],
    padding: Sequence[tuple[int, int]],
    base_dilation: Sequence[int],
    window_dilation: Sequence[int],
) -> jax.Array:
    """The elements of each window, along a new first axis."""
    x = x[None]
    for axis, window in enumerate(window_dimensions):
        geometry = (window_strides[axis], *padding[axis], base_dilation[axis])
        if window == 1 and geometry == (1, 0, 0, 1):
            continue
        windows = _windows(
            x,
            axis + 1,
            window=window,
            stride=window_strides[axis],
            padding=padding[axis],
            base_dilation=base_dilation[axis],
            window_dilation=window_dilation[axis],
            fill=fill,
        )
        windows = jnp.moveaxis(windows, axis + 2, 1)
        x = jnp.reshape(windows, (x.shape[0] * window, *windows.shape[2:]))
    return x


def fold_windows(
    *values: jax.Array, reducer: Callable[..., Sequence[jax.Array]], **geometry: Any
) -> tuple[jax.Array, ...]:
    """Compute ``lax.reduce_window`` with any ``reducer``.

    ``values`` are the operands, followed by their start values.
    """
    operands, starts = values[: len(values) // 2], values[len(values) // 2 :]
    arrays = [
        _all_windows(x, start, **geometry)
        for x, start in zip(operands, starts, strict=True)
    ]
    return fold(arrays, starts, reducer)


def _first_extreme(
    operand: jax.Array, select_prim: Primitive, **geometry: Any
) -> tuple[jax.Array, jax.Array]:
    """The position of the extreme element in each window, and whether there is one.

    The padding is infinite. A window without a finite element has no extreme one.
    """
    is_maximum = select_prim is lax.ge_p
    fill = -np.inf if is_maximum else np.inf
    windows = _all_windows(operand, fill, **geometry)
    position = (jnp.argmax if is_maximum else jnp.argmin)(windows, axis=0)[None]
    return position, jnp.any(windows != fill, axis=0)


def select_and_gather_add(
    tangents: jax.Array, operand: jax.Array, *, select_prim: Primitive, **geometry: Any
) -> jax.Array:
    """The tangent of the extreme element in each window of ``operand``."""
    position, exists = _first_extreme(operand, select_prim, **geometry)
    windows = _all_windows(tangents, 0, **geometry)
    selected = jnp.take_along_axis(windows, position, axis=0)[0]
    return jnp.where(exists, selected, 0)


def select_and_scatter_add(
    source: jax.Array, operand: jax.Array, *, select_prim: Primitive, **geometry: Any
) -> jax.Array:
    """Add each element of ``source`` where its window of ``operand`` is extreme."""
    ones = (1,) * operand.ndim
    geometry |= {"base_dilation": ones, "window_dilation": ones}
    position, _ = _first_extreme(operand, select_prim, **geometry)

    def gather(tangents: jax.Array) -> jax.Array:
        windows = _all_windows(tangents, 0, **geometry)
        return jnp.take_along_axis(windows, position, axis=0)[0]

    (added,) = jax.linear_transpose(gather, operand)(source)
    return added


def convolve(
    lhs: jax.Array,
    rhs: jax.Array,
    *,
    dimension_numbers: lax.ConvDimensionNumbers,
    window_strides: Sequence[int],
    padding: Sequence[tuple[int, int]],
    lhs_dilation: Sequence[int],
    rhs_dilation: Sequence[int],
    feature_group_count: int,
    batch_group_count: int,
) -> jax.Array:
    """Compute ``lax.conv_general_dilated``."""
    lhs_spec, rhs_spec, out_spec = dimension_numbers
    groups = max(feature_group_count, batch_group_count)
    grouped = lhs_spec[0] if batch_group_count > 1 else lhs_spec[1]

    # The labels of the axes: batch b, input feature i, output feature o, group g,
    # and two labels for each spatial axis, the window and the element in it.
    spatial = [("uvwxyz"[n], "klmnpq"[n]) for n in range(len(window_strides))]
    lhs_labels, rhs_labels = [""] * lhs.ndim, [""] * rhs.ndim
    lhs_labels[lhs_spec[0]], lhs_labels[lhs_spec[1]] = "b", "i"
    rhs_labels[rhs_spec[0]], rhs_labels[rhs_spec[1]] = "o", "i"
    for number, (window, element) in enumerate(spatial):
        lhs_labels[lhs_spec[number + 2]] = window + element
        rhs_labels[rhs_spec[number + 2]] = element

    # From the last axis to the first, because each step adds an axis.
    for axis in reversed(range(lhs.ndim)):
        if axis in lhs_spec[2:]:
            number = lhs_spec.index(axis) - 2
            lhs = _windows(
                lhs,
                axis,
                window=rhs.shape[rhs_spec[number + 2]],
                stride=window_strides[number],
                padding=padding[number],
                base_dilation=lhs_dilation[number],
                window_dilation=rhs_dilation[number],
            )
        elif axis == grouped and groups > 1:
            lhs = _split_axis(lhs, axis, groups)
            lhs_labels[axis] = "g" + lhs_labels[axis]
    if groups > 1:
        rhs = _split_axis(rhs, rhs_spec[0], groups)
        rhs_labels[rhs_spec[0]] = "go"

    out_labels = [""] * (len(spatial) + 2)
    out_labels[out_spec[0]] = "b"
    out_labels[out_spec[1]] = "go" if groups > 1 else "o"
    for number, (window, _) in enumerate(spatial):
        out_labels[out_spec[number + 2]] = window
    out = jnp.einsum(
        f"{''.join(lhs_labels)},{''.join(rhs_labels)}->{''.join(out_labels)}", lhs, rhs
    )
    if groups > 1:
        axis = out_spec[1]
        features = out.shape[axis] * out.shape[axis + 1]
        out = jnp.reshape(out, (*out.shape[:axis], features, *out.shape[axis + 2 :]))
    return out


def _split_axis(x: jax.Array, axis: int, groups: int) -> jax.Array:
    size = x.shape[axis] // groups
    return jnp.reshape(x, (*x.shape[:axis], groups, size, *x.shape[axis + 1 :]))
