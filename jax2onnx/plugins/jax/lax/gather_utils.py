# jax2onnx/plugins/jax/lax/gather_utils.py

"""Gather operations, which read windows of an array.

ONNX has two operators for them. ``Gather`` reads positions of one axis, and
``GatherND`` reads positions of the first axes, optionally behind shared batch
axes. A gather operation of JAX with another layout, or with windows that may lie
outside of the array, is traced as calculations around one of these forms.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._complex_utils import ensure_packed_real_pair
from jax2onnx.plugins._ir_shapes import _stamp_type_and_shape
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._index_utils import _cast_to_i64, _const_i64
from jax2onnx.plugins.jax.lax._positions import (
    have_valid_positions,
    nearest_positions,
    with_valid_positions,
)
from jax2onnx.plugins.jax.lax._slice_bounds import is_at_most

_Mode = lax.GatherScatterMode


def sizes_as_array(values: Sequence[Any], dtype: Any) -> Any:
    """An array of sizes, which may be symbolic."""
    if all(isinstance(value, (int, np.integer)) for value in values):
        return np.asarray(values, dtype=dtype)
    return jnp.stack([jnp.asarray(value, dtype=dtype) for value in values])


def positions_on_axis(dtype: Any, shape: Sequence[Any], axis: int) -> Any:
    """An array in which each entry is its position on ``axis``."""
    if all(isinstance(size, int) for size in shape):
        return np.indices(shape)[axis].astype(dtype)
    return lax.broadcasted_iota(dtype, shape, axis)


def offsets_in_window(
    dtype: Any, lengths: Sequence[Any], columns: Sequence[int], count: int
) -> Any:
    """How far each position in a window is from the start of the window.

    The last axis of the result has ``count`` entries. ``columns`` tells which of them
    belong to the axes of the window. The others are zero.
    """
    is_static = all(isinstance(length, int) for length in lengths)
    entries = [(np if is_static else jnp).zeros(lengths, dtype)] * count
    for axis, column in enumerate(columns):
        entries[column] = positions_on_axis(dtype, lengths, axis)
    return (np if is_static else jnp).stack(entries, axis=-1)


def signed_positions(positions: Any) -> Any:
    """``positions`` in a type that also holds negative numbers."""
    if positions.dtype in (np.int32, np.int64):
        return positions
    if positions.dtype in (np.uint32, np.uint64):
        positions = positions.clip(max=np.iinfo(np.int32).max)
    return positions.astype(np.int32)


def _is_full(eqn: JaxprEqn, axes: Sequence[int]) -> bool:
    shape, sizes = eqn.invars[0].aval.shape, eqn.params["slice_sizes"]
    return all(sizes[axis] == shape[axis] for axis in axes)


def _read_axis(eqn: JaxprEqn) -> int | None:
    """The axis that ``Gather`` reads, if ``eqn`` has its layout."""
    numbers, rank = eqn.params["dimension_numbers"], eqn.invars[0].aval.ndim
    if len(numbers.start_index_map) != 1 or numbers.operand_batching_dims:
        return None
    (axis,) = numbers.start_index_map
    batch = eqn.invars[1].aval.ndim - 1
    others = [index for index in range(rank) if index != axis]
    is_along_axis = (
        tuple(numbers.collapsed_slice_dims) == (axis,)
        and tuple(numbers.offset_dims)
        == tuple(index if index < axis else index + batch - 1 for index in others)
        and _is_full(eqn, others)
    )
    return axis if is_along_axis else None


def _shared_axes(eqn: JaxprEqn) -> int | None:
    """The number of batch axes, if ``eqn`` has the layout of ``GatherND``."""
    numbers, rank = eqn.params["dimension_numbers"], eqn.invars[0].aval.ndim
    shared, first = len(numbers.operand_batching_dims), eqn.invars[1].aval.ndim - 1
    end = shared + len(numbers.start_index_map)
    read = tuple(range(shared, end))
    has_layout = (
        bool(read)
        and tuple(numbers.operand_batching_dims) == tuple(range(shared))
        and tuple(numbers.start_indices_batching_dims) == tuple(range(shared))
        and tuple(numbers.start_index_map) == read
        and tuple(numbers.collapsed_slice_dims) == read
        and tuple(numbers.offset_dims) == tuple(range(first, first + rank - end))
        and _is_full(eqn, range(end, rank))
    )
    return shared if has_layout else None


def _emit(
    ctx: LoweringContextProtocol, eqn: JaxprEqn, *, axis: int | None, shared: int
) -> None:
    """Emit ``Gather`` along ``axis``, or else ``GatherND``."""
    operand, indices = eqn.invars
    known = ctx.try_evaluate_const(indices)
    shape = tuple(indices.aval.shape)
    if axis is not None:
        shape = shape[:-1]
    if known is not None:
        known = np.asarray(known).astype(np.int64)
        positions = _const_i64(ctx, known.reshape(shape), "indices")
    else:
        positions = ctx.require_value_for_var(indices)
        if not have_valid_positions():
            axes = eqn.params["dimension_numbers"].start_index_map
            sizes = [operand.aval.shape[axis] for axis in axes]
            positions = nearest_positions(ctx, positions, sizes)
        if axis is None or indices.aval.dtype != np.int32:
            positions = _cast_to_i64(ctx, positions, "gather_positions")
        if axis is not None:
            column = ir.Value(name=ctx.fresh_name("gather_index"), type=positions.type)
            _stamp_type_and_shape(column, shape)
            last = _const_i64(ctx, [indices.aval.ndim - 1], "gather_index_axis")
            ctx.builder.op("Squeeze", [positions, last], output=column)
            positions = column

    data = ctx.require_value_for_var(operand)
    result_shape = tuple(eqn.outvars[0].aval.shape)
    if np.issubdtype(operand.aval.dtype, np.complexfloating):
        # The axis behind the others holds the real and the imaginary part.
        data, _ = ensure_packed_real_pair(ctx, data, name_hint="gather_data")
        result_shape = (*result_shape, 2)
    result = ir.Value(name=ctx.fresh_name("gather_out"), type=data.type)
    _stamp_type_and_shape(result, result_shape)
    if axis is not None:
        ctx.builder.op("Gather", [data, positions], {"axis": axis}, output=result)
    else:
        ctx.builder.op(
            "GatherND", [data, positions], {"batch_dims": shared}, output=result
        )
    ctx.bind_value_for_var(eqn.outvars[0], result)


def _starts_inside(
    starts: Any, limits: Sequence[Any], mode: lax.GatherScatterMode
) -> tuple[Any, Any]:
    """Move windows into the array. The second result tells which ones were there."""
    if mode == _Mode.PROMISE_IN_BOUNDS and not isinstance(starts, np.ndarray):
        return starts, None
    highest = sizes_as_array(limits, starts.dtype)
    if isinstance(highest, np.ndarray) and isinstance(starts, np.ndarray):
        nearest = np.clip(starts, 0, highest)
    elif mode == _Mode.PROMISE_IN_BOUNDS:
        return starts, None
    else:
        nearest = jnp.clip(starts, 0, highest)
    if mode != _Mode.FILL_OR_DROP:
        return nearest, None
    inside = nearest == starts
    inside = inside[..., 0] if inside.shape[-1] == 1 else inside.all(axis=-1)
    if isinstance(inside, np.ndarray) and inside.all():
        return nearest, None
    return nearest, inside


def _read_positions(
    data: jax.Array, positions: Any, *, axis: int | None, shared: int
) -> jax.Array:
    """Read positions of ``axis``, or else of the axes behind ``shared`` ones."""
    count, batch = positions.shape[-1], positions.ndim - 1
    leading = tuple(range(shared))
    read = tuple(range(shared, shared + count)) if axis is None else (axis,)
    kept = [index for index in range(data.ndim) if index not in (*leading, *read)]
    offset = [
        index if axis is not None and index < axis else index - len(read) + batch
        for index in kept
    ]
    if axis is None:
        offset = [index - shared for index in offset]
    return lax.gather(
        data,
        jnp.asarray(positions),
        lax.GatherDimensionNumbers(tuple(offset), read, read, leading, leading),
        [data.shape[index] if index in kept else 1 for index in range(data.ndim)],
        mode=_Mode.PROMISE_IN_BOUNDS,
    )


def _read_windows(
    operand: jax.Array,
    indices: Any,
    *,
    one_start: Sequence[Any] | None,
    numbers: lax.GatherDimensionNumbers,
    sizes: Sequence[Any],
    mode: lax.GatherScatterMode,
    fill_value: Any,
) -> jax.Array:
    """Any gather operation, with one of the two layouts that ONNX has.

    ``one_start`` is where the only window begins, if this is known.
    """
    named = tuple(numbers.start_index_map)
    shared = tuple(numbers.operand_batching_dims)
    removed = {*numbers.collapsed_slice_dims, *shared}
    axes = range(operand.ndim)
    for axis in axes:
        if axis not in (*named, *shared) and sizes[axis] != operand.shape[axis]:
            operand = lax.slice_in_dim(operand, 0, sizes[axis], axis=axis)

    limits = [operand.shape[axis] - sizes[axis] for axis in named]
    starts, inside = _starts_inside(signed_positions(indices), limits, mode)
    # A window as long as the axis starts at zero.
    read = [axis for axis in named if sizes[axis] != operand.shape[axis]]
    inner = [axis for axis in read if axis not in removed]
    kept = [axis for axis in axes if axis not in read and axis not in removed]
    batch = starts.shape[:-1]
    # Dimensions of the results: an axis of the operand, or one of the indices.
    window_axes = iter(axis for axis in axes if axis not in removed)
    batch_axes = iter(range(len(batch)))
    wanted: list[tuple[str, int]] = [
        (
            ("operand", next(window_axes))
            if index in numbers.offset_dims
            else ("indices", next(batch_axes))
        )
        for index in range(len(batch) + len(numbers.offset_dims))
    ]
    in_indices = [("indices", axis) for axis in numbers.start_indices_batching_dims]

    has_one_window = all(size == 1 for size in batch)
    if has_one_window and one_start is None and isinstance(starts, np.ndarray):
        one_start = starts.reshape(-1).tolist()
    if has_one_window and read and (inner or one_start is not None):
        length = [1 if axis in shared else sizes[axis] for axis in axes]
        zero = 0 if one_start is not None else starts.dtype.type(0)
        first: list[Any] = [zero] * operand.ndim
        for axis in read:
            column = named.index(axis)
            first[axis] = (
                starts.reshape(-1)[column] if one_start is None else one_start[column]
            )
        if one_start is None:
            window = lax.dynamic_slice(operand, first, length)
        else:
            ends = [start + size for start, size in zip(first, length, strict=True)]
            window = lax.slice(operand, first, ends)
        window = lax.squeeze(window, tuple(removed))
        result = lax.expand_dims(
            window, [i for i, (source, _) in enumerate(wanted) if source == "indices"]
        )
    else:
        columns = [named.index(axis) for axis in read]
        unread = [axis for axis in removed if axis not in (*read, *shared)]
        operand = lax.squeeze(operand, unread)
        place = {axis: axis - sum(u < axis for u in unread) for axis in axes}
        if not read:
            found = [*in_indices, *(("operand", axis) for axis in kept)]
            order = np.argsort([wanted.index(label) for label in found])
            data = lax.transpose(
                operand, [place[(*shared, *kept)[index]] for index in order]
            )
            shape = [
                batch[axis] if source == "indices" else sizes[axis]
                for source, axis in wanted
            ]
            result = lax.broadcast_in_dim(
                data, shape, sorted(wanted.index(label) for label in found)
            )
        else:
            if columns != list(range(len(named))):
                starts = (
                    starts[..., columns]
                    if isinstance(starts, np.ndarray)
                    else jnp.take(starts, np.asarray(columns), axis=-1)
                )
            others = [
                axis
                for axis in range(len(batch))
                if axis not in numbers.start_indices_batching_dims
            ]
            order = [*numbers.start_indices_batching_dims, *others]
            if order != sorted(order):
                transpose = (
                    np.transpose if isinstance(starts, np.ndarray) else lax.transpose
                )
                starts = transpose(starts, [*order, len(batch)])
            if inner:
                offsets = offsets_in_window(
                    starts.dtype,
                    [sizes[axis] for axis in inner],
                    [read.index(axis) for axis in inner],
                    len(read),
                )
                starts = starts.reshape(
                    *starts.shape[:-1], *(1 for _ in inner), len(read)
                )
                if not isinstance(offsets, np.ndarray) or offsets.any():
                    starts = starts + offsets
            positions = [
                *in_indices,
                *(("indices", axis) for axis in others),
                *(("operand", axis) for axis in inner),
            ]
            if len(read) == 1 and not shared:
                along = place[read[0]]
                result = _read_positions(operand, starts, axis=along, shared=0)
                before = [axis for axis in kept if axis < read[0]]
                after = [axis for axis in kept if axis > read[0]]
            else:
                data = lax.transpose(
                    operand, [place[axis] for axis in (*shared, *read, *kept)]
                )
                result = _read_positions(data, starts, axis=None, shared=len(shared))
                before, after = [], kept
            found = [
                *(("operand", axis) for axis in before),
                *positions,
                *(("operand", axis) for axis in after),
            ]
            result = lax.transpose(result, [found.index(label) for label in wanted])

    if inside is None:
        return result
    if inside.ndim:
        inside = lax.expand_dims(jnp.asarray(inside), numbers.offset_dims)
    return jnp.where(inside, result, jnp.asarray(fill_value, result.dtype))


def lower_gather(ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
    """Lower ``eqn``, which reads windows of an array."""
    mode = eqn.params["mode"]
    if mode not in (_Mode.PROMISE_IN_BOUNDS, _Mode.FILL_OR_DROP, _Mode.CLIP):
        raise NotImplementedError(f"lax.gather with mode {mode}")
    operand, indices = eqn.invars
    limits = [
        operand.aval.shape[axis] - eqn.params["slice_sizes"][axis]
        for axis in eqn.params["dimension_numbers"].start_index_map
    ]
    known, one_start = ctx.try_evaluate_const(indices), None
    if known is not None:
        columns = np.asarray(known).reshape(-1, len(limits)).T
        if all(
            is_at_most(0, column.min(initial=0))
            and is_at_most(column.max(initial=0), limit)
            for column, limit in zip(columns.astype(object), limits, strict=True)
        ):
            mode = _Mode.PROMISE_IN_BOUNDS
        elif mode == _Mode.PROMISE_IN_BOUNDS:
            # XLA moves the windows into the array also where JAX promises valid
            # indices, as it does in the derivative of a clipped scatter.
            mode = _Mode.CLIP
    elif mode == _Mode.PROMISE_IN_BOUNDS and not have_valid_positions():
        # JAX uses this mode for ``x[i]``, and XLA reads the nearest element.
        mode = _Mode.CLIP
    if known is None and all(size == 1 for size in indices.aval.shape[:-1]):
        one_start = ctx.known_integers(indices)
        if one_start is not None and mode != _Mode.PROMISE_IN_BOUNDS:
            if all(
                is_at_most(0, start) and is_at_most(start, limit)
                for start, limit in zip(one_start, limits, strict=True)
            ):
                mode = _Mode.PROMISE_IN_BOUNDS
            else:
                one_start = None
    has_valid_positions = mode == _Mode.PROMISE_IN_BOUNDS
    can_be_moved = (
        mode == _Mode.CLIP
        and known is None
        and indices.aval.dtype in (np.int32, np.int64)
    )
    if one_start is None and (has_valid_positions or can_be_moved):
        axis, shared = _read_axis(eqn), _shared_axes(eqn)
        if axis is not None or shared is not None:
            _emit(ctx, eqn, axis=axis, shared=shared or 0)
            return

    def read(operand: jax.Array, indices: jax.Array) -> jax.Array:
        return _read_windows(
            operand,
            indices if known is None else np.asarray(known),
            one_start=one_start,
            numbers=eqn.params["dimension_numbers"],
            sizes=eqn.params["slice_sizes"],
            mode=mode,
            fill_value=eqn.params["fill_value"],
        )

    with with_valid_positions():
        lower_decomposition(ctx, eqn, read)
