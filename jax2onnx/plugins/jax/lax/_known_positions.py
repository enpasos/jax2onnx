# jax2onnx/plugins/jax/lax/_known_positions.py

"""Array updates at positions that are known during the conversion.

``x.at[:, 1:3].set(y)`` names its positions with constants. The model then joins
the unchanged parts of the array and the new one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any, Final

import jax
from jax import lax
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.lax._slice_bounds import is_at_most

# More constant positions would make the file large.
_MAX_POSITIONS: Final[int] = 65_536

COMBINE: Final[dict[str, Callable[[jax.Array, jax.Array], jax.Array]]] = {
    "none": lambda old, new: new,
    "add": lax.add,
    "sub": lax.sub,
    "mul": lax.mul,
    "max": lax.max,
    "min": lax.min,
}


def update_window(
    operand: jax.Array, update: jax.Array, starts: Sequence[Any], *, reduction: str
) -> jax.Array:
    """Combine ``update`` with the window of ``operand`` that begins at ``starts``."""
    for axis, (size, total) in enumerate(zip(update.shape, operand.shape, strict=True)):
        if size == total:
            continue
        start, limit = starts[axis], starts[axis] + size
        window = lax.slice_in_dim(operand, start, limit, axis=axis)
        inner = [0 if index == axis else begin for index, begin in enumerate(starts)]
        parts = [update_window(window, update, inner, reduction=reduction)]
        if start != 0:
            parts.insert(0, lax.slice_in_dim(operand, 0, start, axis=axis))
        if limit != total:
            parts.append(lax.slice_in_dim(operand, limit, total, axis=axis))
        return lax.concatenate(parts, axis)
    return COMBINE[reduction](operand, update)


@dataclass(frozen=True)
class KnownWindows:
    """The windows that a scatter operation updates."""

    starts: np.ndarray  # One row for each window, one column for each axis.
    inside: np.ndarray
    sizes: tuple[Any, ...]
    written: tuple[int, ...]  # The axes on which a window has a position.

    @property
    def points(self) -> int:
        """The number of positions on the written axes that a window updates."""
        return math.prod(self.sizes[axis] for axis in self.written)

    @property
    def are_distinct(self) -> bool:
        """Whether no two windows overlap."""
        lengths = [self.sizes[axis] for axis in self.written]
        offsets = np.indices(lengths).reshape(len(lengths), self.points).T
        positions = self.starts[:, None, list(self.written)] + offsets
        positions = positions.reshape(len(self.starts) * self.points, len(lengths))
        return len(np.unique(positions, axis=0)) == len(positions)


def window_sizes(eqn: JaxprEqn) -> tuple[Any, ...]:
    """The size of an updated window on each axis of the operand."""
    operand, _, updates = eqn.invars
    numbers = eqn.params["dimension_numbers"]
    removed = {*numbers.inserted_window_dims, *numbers.operand_batching_dims}
    window = iter(updates.aval.shape[axis] for axis in numbers.update_window_dims)
    return tuple(
        1 if axis in removed else next(window) for axis in range(operand.aval.ndim)
    )


def one_known_window(
    ctx: LoweringContextProtocol, eqn: JaxprEqn
) -> tuple[list[Any], tuple[Any, ...]] | None:
    """The start and the sizes of the window that a scatter operation updates.

    Both can contain symbolic sizes. The result is None if there are several
    windows, or if the window could lie outside of the operand.
    """
    operand, indices, _ = eqn.invars
    numbers = eqn.params["dimension_numbers"]
    named = numbers.scatter_dims_to_operand_dims
    if any(size != 1 for size in indices.aval.shape[:-1]):
        return None
    entries = ctx.known_integers(indices)
    if entries is None:
        return None
    sizes = window_sizes(eqn)
    starts: list[Any] = [0] * len(sizes)
    for axis, start in zip(named, entries, strict=True):
        limit = operand.aval.shape[axis] - sizes[axis]
        if not (is_at_most(0, start) and is_at_most(start, limit)):
            return None
        starts[axis] = start
    return starts, sizes


def known_windows(ctx: LoweringContextProtocol, eqn: JaxprEqn) -> KnownWindows | None:
    """The windows of a scatter operation, if its indices are constants."""
    operand, indices_var, _ = eqn.invars
    indices = ctx.try_evaluate_const(indices_var)
    if indices is None:
        return None
    numbers = eqn.params["dimension_numbers"]
    shape = operand.aval.shape
    removed = {*numbers.inserted_window_dims, *numbers.operand_batching_dims}
    sizes = window_sizes(eqn)
    written = tuple(
        axis
        for axis in range(len(shape))
        if axis in removed or sizes[axis] != shape[axis]
    )
    if not all(
        isinstance(size, int) for axis in written for size in (sizes[axis], shape[axis])
    ):
        return None
    batch = indices.shape[:-1]
    count = math.prod(batch)
    if (count > 1 and not written) or count * math.prod(
        sizes[axis] for axis in written
    ) > _MAX_POSITIONS:
        return None

    starts = np.zeros((count, len(shape)), dtype=np.int64)
    columns = indices.reshape(count, indices.shape[-1])
    starts[:, list(numbers.scatter_dims_to_operand_dims)] = columns
    positions = np.indices(batch).reshape(len(batch), count)
    for axis, batch_axis in zip(
        numbers.operand_batching_dims, numbers.scatter_indices_batching_dims
    ):
        starts[:, axis] = positions[batch_axis]

    limits: np.ndarray = np.zeros(len(shape), dtype=np.int64)
    for axis in written:
        limits[axis] = shape[axis] - sizes[axis]
    if eqn.params["mode"] == lax.GatherScatterMode.CLIP:
        starts = np.clip(starts, 0, limits)
    inside = np.all((starts >= 0) & (starts <= limits), axis=1)
    return KnownWindows(starts, inside, sizes, written)


def has_one_window_per_entry(
    numbers: lax.ScatterDimensionNumbers, batch: Sequence[Any]
) -> bool:
    """Whether a scatter operation updates one window in each entry of a batch.

    ``batch`` is the shape of the indices without their last axis.
    """
    entries = numbers.scatter_indices_batching_dims
    windows = math.prod(n for axis, n in enumerate(batch) if axis not in entries)
    return bool(windows == 1)


def updates_every_position_once(ctx: LoweringContextProtocol, eqn: JaxprEqn) -> bool:
    """Whether no two windows of a scatter operation overlap."""
    numbers, batch = eqn.params["dimension_numbers"], eqn.invars[1].aval.shape[:-1]
    if eqn.params["unique_indices"] or has_one_window_per_entry(numbers, batch):
        return True
    windows = known_windows(ctx, eqn)
    return windows is not None and windows.are_distinct
