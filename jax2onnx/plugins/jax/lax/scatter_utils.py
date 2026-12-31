# jax2onnx/plugins/jax/lax/scatter_utils.py

"""Scatter operations, which update windows of an array.

ONNX has two operators for them. ``ScatterND`` writes at positions of the first
axes, and ``ScatterElements`` along one axis. A scatter operation of JAX with
another layout, or with windows that may lie outside of the array, is traced as
calculations around one of these forms.

``ScatterND`` is faster, but threads of ONNX Runtime lose updates of a position that
several windows update. ``ScatterElements`` has no such error.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
import math
from typing import Any, Final

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import _stamp_type_and_shape
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._index_utils import _cast_to_i64, _const_i64
from jax2onnx.plugins.jax.lax._known_positions import (
    KnownWindows,
    has_one_window_per_entry,
    known_windows,
    one_known_window,
    update_window,
    updates_every_position_once,
    window_sizes,
)
from jax2onnx.plugins.jax.lax._positions import (
    are_valid,
    have_valid_positions,
    with_nearest_windows,
    with_valid_positions,
)
from jax2onnx.plugins.jax.lax._reducers import identity
from jax2onnx.plugins.jax.lax._slice_bounds import is_at_most
from jax2onnx.plugins.jax.lax.gather_utils import (
    offsets_in_window,
    positions_on_axis,
    signed_positions,
    sizes_as_array,
)

# Constant positions up to this number need no operator that repeats them.
_MAX_REPEATED: Final[int] = 1_024

# ONNX Runtime divides a ``ScatterND`` among threads from 210,000 new values on.
_MAX_VALUES_FOR_ONE_THREAD: Final[int] = 200_000

_SCATTER: Final[dict[str, Callable[..., jax.Array]]] = {
    "none": lax.scatter,
    "add": lax.scatter_add,
    "mul": lax.scatter_mul,
    "max": lax.scatter_max,
    "min": lax.scatter_min,
}


def _written_axis(eqn: JaxprEqn) -> int | None:
    """The axis that ``ScatterElements`` updates, if ``eqn`` has its layout."""
    numbers, updates = eqn.params["dimension_numbers"], eqn.invars[2].aval
    if len(eqn.invars[1].aval.shape) != 2:
        return None
    if len(numbers.scatter_dims_to_operand_dims) != 1 or numbers.operand_batching_dims:
        return None
    (axis,) = numbers.scatter_dims_to_operand_dims
    others = tuple(index for index in range(updates.ndim) if index != axis)
    is_along_axis = (
        tuple(numbers.inserted_window_dims) == (axis,)
        and tuple(numbers.update_window_dims) == others
    )
    return axis if is_along_axis else None


def _writes_leading_positions(eqn: JaxprEqn) -> bool:
    """Whether ``eqn`` has the layout of ``ScatterND``."""
    numbers, updates = eqn.params["dimension_numbers"], eqn.invars[2].aval
    indices = eqn.invars[1].aval
    leading = tuple(range(indices.shape[-1]))
    return (
        tuple(numbers.scatter_dims_to_operand_dims) == leading
        and tuple(numbers.inserted_window_dims) == leading
        and tuple(numbers.update_window_dims)
        == tuple(range(indices.ndim - 1, updates.ndim))
        and not numbers.operand_batching_dims
        and bool(leading)
    )


def _may_lose_updates(updates: Any, *, reduction: str, unique_indices: bool) -> bool:
    """Whether threads of ``ScatterND`` could update the same position at once.

    JAX does not define which value remains if a position is set several times.
    """
    if reduction == "none" or unique_indices:
        return False
    return not is_at_most(math.prod(updates.shape), _MAX_VALUES_FOR_ONE_THREAD)


def _write_along_joined_axes(
    data: jax.Array, positions: jax.Array, updates: jax.Array, *, reduction: str
) -> jax.Array:
    """Update ``data`` at positions of its first axes, which become a single axis."""
    *batch, count = positions.shape
    rows, sizes, kept = math.prod(batch), data.shape[:count], data.shape[count:]
    positions = lax.reshape(positions, (rows, count))
    if count > 1:
        steps = [math.prod(sizes[axis + 1 :]) for axis in range(count)]
        with jax.enable_x64(True):  # There may be more places than INT32 can count.
            positions = lax.convert_element_type(positions, np.int64)
            column = sizes_as_array(steps, np.int64).reshape(count, 1)
            positions = lax.dot(positions, column)
    result = _write(
        lax.reshape(data, (math.prod(sizes), *kept)),
        positions,
        lax.reshape(updates, (rows, *kept)),
        axis=0,
        reduction=reduction,
        unique_indices=False,
    )
    return lax.reshape(result, data.shape)


def _write(
    data: jax.Array,
    positions: jax.Array,
    updates: jax.Array,
    *,
    axis: int | None,
    reduction: str,
    unique_indices: bool,
) -> jax.Array:
    """Update ``data`` at positions of ``axis``, or else of its first axes."""
    if axis is None and _may_lose_updates(
        updates, reduction=reduction, unique_indices=unique_indices
    ):
        return _write_along_joined_axes(data, positions, updates, reduction=reduction)
    count = positions.shape[-1]
    axes = tuple(range(count)) if axis is None else (axis,)
    first = positions.ndim - 1
    window = [
        index
        for index in range(updates.ndim)
        if (index >= first if axis is None else index != axis)
    ]
    return _SCATTER[reduction](
        data,
        positions,
        updates,
        lax.ScatterDimensionNumbers(tuple(window), axes, axes),
        unique_indices=unique_indices,
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def _read(data: jax.Array, positions: jax.Array, *, axis: int | None) -> jax.Array:
    """The values that ``_write`` replaces."""
    count, first = positions.shape[-1], positions.ndim - 1
    axes = tuple(range(count)) if axis is None else (axis,)
    kept = [index for index in range(data.ndim) if index not in axes]
    offset = kept if axis is not None else range(first, first + len(kept))
    return lax.gather(
        data,
        positions,
        lax.GatherDimensionNumbers(tuple(offset), axes, axes),
        [1 if index in axes else data.shape[index] for index in range(data.ndim)],
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def _starts(
    operand: jax.Array,
    indices: jax.Array,
    sizes: Sequence[Any],
    numbers: lax.ScatterDimensionNumbers,
) -> tuple[jax.Array, list[int]]:
    """Where the windows start, with one column for each axis in the second result."""
    indices = signed_positions(indices)
    batch, last = indices.shape[:-1], indices.ndim - 1
    named = [*numbers.operand_batching_dims, *numbers.scatter_dims_to_operand_dims]
    others = [
        axis
        for axis in range(operand.ndim)
        if axis not in named and sizes[axis] != operand.shape[axis]
    ]
    columns = [
        positions_on_axis(indices.dtype, (*batch, 1), axis)
        for axis in numbers.scatter_indices_batching_dims
    ]
    columns.append(indices)
    if others:
        columns.append(jnp.zeros((*batch, len(others)), indices.dtype))
    starts = columns[0] if len(columns) == 1 else lax.concatenate(columns, last)
    axes = [*named, *others]
    if axes != sorted(axes):
        starts = jnp.take(starts, np.argsort(axes), axis=last)
    return starts, sorted(axes)


def _update_windows(
    operand: jax.Array,
    indices: jax.Array,
    updates: jax.Array,
    *,
    numbers: lax.ScatterDimensionNumbers,
    mode: lax.GatherScatterMode,
    reduction: str,
    unique_indices: bool,
) -> jax.Array:
    """Any scatter operation, with one of the two layouts that ONNX has."""
    removed = {*numbers.inserted_window_dims, *numbers.operand_batching_dims}
    window_axes = (axis for axis in range(operand.ndim) if axis not in removed)
    in_updates = dict(zip(window_axes, numbers.update_window_dims, strict=True))
    sizes = [
        updates.shape[in_updates[axis]] if axis in in_updates else 1
        for axis in range(operand.ndim)
    ]
    starts, written = _starts(operand, indices, sizes, numbers)
    if not written:
        raise NotImplementedError("Several updates of a whole array")
    batch = starts.shape[:-1]
    totals = sizes_as_array([operand.shape[axis] for axis in written], starts.dtype)
    limits = sizes_as_array(
        [operand.shape[axis] - sizes[axis] for axis in written], starts.dtype
    )
    axis = written[0] if len(written) == 1 and written[0] > 0 else None

    inside = None
    has_spare_places = False
    if mode == lax.GatherScatterMode.CLIP:
        starts = jnp.clip(starts, 0, limits)
    elif mode == lax.GatherScatterMode.FILL_OR_DROP:
        one_each = has_one_window_per_entry(numbers, batch)
        if reduction == "none":
            has_spare_places = math.prod(batch) != 1
        elif axis is None and unique_indices and not one_each:
            has_spare_places = _may_lose_updates(
                updates, reduction=reduction, unique_indices=False
            )
        if has_spare_places:
            # Windows outside write to one more place on each axis, removed later.
            starts = jnp.where((starts < 0) | (starts > limits), totals, starts)
        else:
            # The nearest place of a window outside may belong to another window.
            unique_indices = one_each
            nearest = jnp.clip(starts, 0, limits)
            inside = nearest == starts
            if len(written) > 1:
                inside = jnp.all(inside, axis=-1, keepdims=True)
            starts = nearest

    # A window that is larger than one position becomes several positions.
    inner = [axis for axis in written if axis in in_updates]
    lengths = [sizes[axis] for axis in inner]
    positions = lax.expand_dims(
        starts, tuple(range(len(batch), len(batch) + len(lengths)))
    )
    if math.prod(lengths) != 1:
        columns = [written.index(axis) for axis in inner]
        positions = positions + offsets_in_window(
            starts.dtype, lengths, columns, len(written)
        )
        if has_spare_places:
            positions = jnp.minimum(positions, totals)

    kept = [axis for axis in range(operand.ndim) if axis not in written]
    outer = [
        axis for axis in range(updates.ndim) if axis not in numbers.update_window_dims
    ]
    repeated = [*outer, *(in_updates[axis] for axis in inner)]
    if axis is None:
        order = [*written, *kept]
        data = lax.transpose(operand, order)
        updates = lax.transpose(
            updates, [*repeated, *(in_updates[index] for index in kept)]
        )
        spread = [*batch, *(1 for _ in range(updates.ndim - len(batch)))]
        shape = None
    else:
        order, data = list(range(operand.ndim)), operand
        count = math.prod(positions.shape[:-1])
        positions = lax.reshape(positions, (count, 1))
        updates = lax.transpose(
            updates,
            [
                *(in_updates[index] for index in kept if index < axis),
                *repeated,
                *(in_updates[index] for index in kept if index > axis),
            ],
        )
        shape = [operand.shape[index] for index in range(operand.ndim)]
        shape[axis] = count
        updates = lax.reshape(updates, shape)
        spread = [1 for _ in shape]
        spread[axis] = count

    if inside is not None:
        if math.prod(batch) == 1:
            spread = [1 for _ in spread]
        elif axis is not None and math.prod(lengths) != 1:
            inside = jnp.broadcast_to(inside, (*batch, *lengths))
        neutral = (
            _read(data, positions, axis=axis)
            if reduction == "none"
            else identity(reduction, operand.dtype)
        )
        updates = jnp.where(lax.reshape(inside, spread), updates, neutral)
    write = partial(
        _write, axis=axis, reduction=reduction, unique_indices=unique_indices
    )
    if has_spare_places:
        added = [(0, 1 if index in written else 0, 0) for index in order]
        padded = lax.pad(data, jnp.zeros((), data.dtype), added)
        result = write(padded, positions, updates)
        result = lax.slice(result, [0] * data.ndim, data.shape)
    else:
        result = write(data, positions, updates)
    return lax.transpose(result, np.argsort(order))


def _update_known_windows(
    operand: jax.Array,
    indices: jax.Array,
    updates: jax.Array,
    *,
    windows: KnownWindows,
    numbers: lax.ScatterDimensionNumbers,
    reduction: str,
    unique_indices: bool,
) -> jax.Array:
    """Update several windows, without those that lie outside of the array."""
    window_dims = tuple(numbers.update_window_dims)
    starts: np.ndarray = windows.starts[:, list(windows.written)].astype(np.int32)
    if windows.inside.all():
        starts = starts.reshape(*indices.shape[:-1], len(windows.written))
    else:
        outer = [axis for axis in range(updates.ndim) if axis not in window_dims]
        updates = lax.transpose(updates, [*outer, *window_dims])
        updates = lax.reshape(updates, (len(starts), *updates.shape[len(outer) :]))
        window_dims = tuple(range(1, updates.ndim))
        starts = starts[windows.inside]
        updates = jnp.take(updates, np.flatnonzero(windows.inside), axis=0)
    removed = (*numbers.inserted_window_dims, *numbers.operand_batching_dims)
    return _update_windows(
        operand,
        jnp.asarray(starts),
        updates,
        numbers=lax.ScatterDimensionNumbers(
            window_dims, tuple(sorted(removed)), windows.written
        ),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
        reduction=reduction,
        unique_indices=unique_indices,
    )


def _positions_along_axis(
    ctx: LoweringContextProtocol, eqn: JaxprEqn, axis: int
) -> ir.Value:
    """The positions as ``ScatterElements`` expects them: one for every update."""
    _, indices, updates = eqn.invars
    shape = updates.aval.shape
    aligned = tuple(size if index == axis else 1 for index, size in enumerate(shape))
    is_static = all(isinstance(size, int) for size in shape)
    known = ctx.try_evaluate_const(indices)
    if known is not None:
        column: np.ndarray = known.reshape(aligned).astype(np.int64)
        if is_static and math.prod(shape) <= _MAX_REPEATED:
            return _const_i64(ctx, np.broadcast_to(column, shape), "scatter_positions")
        positions = _const_i64(ctx, column, "scatter_column")
    else:
        positions = _cast_to_i64(ctx, ctx.require_value_for_var(indices), "positions")
        if indices.aval.shape != aligned:
            target = [-1 if index == axis else 1 for index in range(len(shape))]
            positions = ctx.builder.op(
                "Reshape",
                [positions, _const_i64(ctx, target, "scatter_column_shape")],
                output=ir.Value(
                    name=ctx.fresh_name("scatter_column"),
                    type=ir.TensorType(ir.DataType.INT64),
                ),
            )
        _stamp_type_and_shape(positions, aligned)
    if aligned == shape:
        return positions
    if is_static:
        target_shape = _const_i64(ctx, np.asarray(shape), "scatter_updates_shape")
    else:
        target_shape = ir.Value(
            name=ctx.fresh_name("scatter_updates_shape"),
            type=ir.TensorType(ir.DataType.INT64),
        )
        _stamp_type_and_shape(target_shape, (len(shape),))
        ctx.builder.op(
            "Shape", [ctx.require_value_for_var(updates)], output=target_shape
        )
    repeated = ir.Value(
        name=ctx.fresh_name("scatter_positions"), type=ir.TensorType(ir.DataType.INT64)
    )
    _stamp_type_and_shape(repeated, shape)
    ctx.builder.op("Expand", [positions, target_shape], output=repeated)
    return repeated


def _emit(
    ctx: LoweringContextProtocol, eqn: JaxprEqn, *, axis: int | None, reduction: str
) -> None:
    operand, indices, updates = eqn.invars
    if axis is not None:
        positions = _positions_along_axis(ctx, eqn, axis)
    else:
        known = ctx.try_evaluate_const(indices)
        positions = (
            _cast_to_i64(ctx, ctx.require_value_for_var(indices), "scatter_positions")
            if known is None
            else _const_i64(ctx, known, "scatter_positions")
        )
    attributes: dict[str, Any] = {} if axis is None else {"axis": axis}
    if reduction != "none":
        attributes["reduction"] = reduction
    data = ctx.require_value_for_var(operand)
    result = ir.Value(name=ctx.fresh_name("scatter_out"), type=data.type)
    _stamp_type_and_shape(result, eqn.outvars[0].aval.shape)
    ctx.builder.op(
        "ScatterND" if axis is None else "ScatterElements",
        [data, positions, ctx.require_value_for_var(updates)],
        attributes,
        output=result,
    )
    ctx.bind_value_for_var(eqn.outvars[0], result)


def _updates_lie_inside(ctx: LoweringContextProtocol, eqn: JaxprEqn) -> bool:
    shape, sizes = eqn.invars[0].aval.shape, window_sizes(eqn)
    axes = eqn.params["dimension_numbers"].scatter_dims_to_operand_dims
    places = [shape[axis] - sizes[axis] + 1 for axis in axes]
    return are_valid(ctx, ctx.require_value_for_var(eqn.invars[1]), places)


def lower_scatter(
    ctx: LoweringContextProtocol, eqn: JaxprEqn, *, reduction: str
) -> None:
    """Lower ``eqn``, which combines windows by ``reduction``, or replaces them."""
    numbers, mode = eqn.params["dimension_numbers"], eqn.params["mode"]
    if mode == lax.GatherScatterMode.PROMISE_IN_BOUNDS and reduction == "add":
        # JAX also makes this promise for the derivative of ``x[i]``, where nothing
        # ensures it. XLA ignores updates outside of the array.
        if not (have_valid_positions() or _updates_lie_inside(ctx, eqn)):
            mode = lax.GatherScatterMode.FILL_OR_DROP
    unique_indices = reduction != "none" and updates_every_position_once(ctx, eqn)
    if mode == lax.GatherScatterMode.PROMISE_IN_BOUNDS and reduction != "sub":
        axis = _written_axis(eqn)
        is_scatter_nd = _writes_leading_positions(eqn) and not _may_lose_updates(
            eqn.invars[2].aval, reduction=reduction, unique_indices=unique_indices
        )
        if is_scatter_nd or axis is not None:
            axis = None if is_scatter_nd else axis
            _emit(ctx, eqn, axis=axis, reduction=reduction)
            return

    windows = known_windows(ctx, eqn)
    one_window = one_known_window(ctx, eqn) if windows is None else None
    if windows is not None and not windows.inside.any():
        ctx.bind_value_for_var(eqn.outvars[0], ctx.require_value_for_var(eqn.invars[0]))
        return
    if mode == lax.GatherScatterMode.CLIP and windows is one_window is None:
        axes, sizes = "scatter_dims_to_operand_dims", window_sizes(eqn)
        moved = with_nearest_windows(ctx, eqn, axes, sizes)
        if moved is not None:
            with with_valid_positions():
                lower_scatter(ctx, moved, reduction=reduction)
            return
    is_leading_position = (
        windows is not None
        and windows.points == 1
        and windows.written == tuple(range(len(windows.written)))
        and len(windows.written) > 0
    )

    def update(operand: jax.Array, indices: jax.Array, updates: jax.Array) -> jax.Array:
        if one_window is not None:
            starts, sizes = one_window
            window = lax.reshape(updates, sizes)
            return update_window(operand, window, starts, reduction=reduction)
        if windows is not None and len(windows.starts) == 1 and not is_leading_position:
            return update_window(
                operand,
                lax.reshape(updates, windows.sizes),
                windows.starts[0].tolist(),
                reduction=reduction,
            )
        if reduction == "sub":
            updates = lax.neg(updates)
        operator = "add" if reduction == "sub" else reduction
        if windows is not None:
            return _update_known_windows(
                operand,
                indices,
                updates,
                windows=windows,
                numbers=numbers,
                reduction=operator,
                unique_indices=unique_indices,
            )
        return _update_windows(
            operand,
            indices,
            updates,
            numbers=numbers,
            mode=mode,
            reduction=operator,
            unique_indices=unique_indices,
        )

    with with_valid_positions():
        lower_decomposition(ctx, eqn, update)
