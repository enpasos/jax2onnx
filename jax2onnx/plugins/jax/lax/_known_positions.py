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
    operand: jax.Array, update: jax.Array, starts: Sequence[int], *, reduction: str
) -> jax.Array:
    """Combine ``update`` with the window of ``operand`` that begins at ``starts``."""
    for axis, (size, total) in enumerate(zip(update.shape, operand.shape, strict=True)):
        if size == total:
            continue
        start, limit = starts[axis], starts[axis] + size
        window = lax.slice_in_dim(operand, start, limit, axis=axis)
        inner = [0 if index == axis else begin for index, begin in enumerate(starts)]
        parts = [update_window(window, update, inner, reduction=reduction)]
        if start > 0:
            parts.insert(0, lax.slice_in_dim(operand, 0, start, axis=axis))
        if limit < total:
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


def known_windows(ctx: LoweringContextProtocol, eqn: JaxprEqn) -> KnownWindows | None:
    """The windows of a scatter operation, if its indices are constants."""
    operand, indices_var, updates = eqn.invars
    indices = ctx.try_evaluate_const(indices_var)
    if indices is None:
        return None
    numbers = eqn.params["dimension_numbers"]
    shape = operand.aval.shape
    removed = {*numbers.inserted_window_dims, *numbers.operand_batching_dims}
    window = iter(updates.aval.shape[axis] for axis in numbers.update_window_dims)
    sizes = tuple(1 if axis in removed else next(window) for axis in range(len(shape)))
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


def updates_every_position_once(ctx: LoweringContextProtocol, eqn: JaxprEqn) -> bool:
    """Whether no two windows of a scatter operation overlap."""
    if eqn.params["unique_indices"] or eqn.invars[1].aval.shape[:-1] in {(), (1,)}:
        return True
    windows = known_windows(ctx, eqn)
    return windows is not None and windows.are_distinct
