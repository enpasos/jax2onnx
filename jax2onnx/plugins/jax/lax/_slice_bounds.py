# jax2onnx/plugins/jax/lax/_slice_bounds.py

"""Slices whose bounds need no calculation when the model runs.

ONNX counts negative bounds from the end of an axis and moves bounds outside of
the axis to its ends. For ``x[-3:]`` and ``x[:-1]``, a constant therefore replaces
the size of a symbolic axis.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

from jax import core
import numpy as np
import onnx_ir as ir

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.lax._index_utils import (
    _builder_op,
    _const_i64,
    _lower_i64_vector,
)
from jax2onnx.utils.shape_poly import dim_expr_constant_value, is_dim_expr

_END: Final[int] = np.iinfo(np.int64).max


def is_at_most(smaller: Any, larger: Any) -> bool:
    """Whether ``smaller <= larger`` holds for every size of the symbolic axes."""
    try:
        return bool(smaller <= larger)
    except Exception:  # JAX raises an error if the answer depends on the size.
        return False


def _operands(size: Any, operation: str) -> tuple[Any, ...]:
    """The operands of ``size`` if it is the result of ``operation`` alone."""
    if not is_dim_expr(size) or len(size._sorted_terms) != 1:
        return ()
    ((term, count),) = size._sorted_terms
    if count != 1 or len(term._factors) != 1:
        return ()
    ((factor, power),) = term._factors
    if power != 1 or factor.operation != operation:
        return ()
    numbers = [dim_expr_constant_value(operand) for operand in factor.operands]
    return tuple(
        operand if number is None else number
        for operand, number in zip(factor.operands, numbers, strict=True)
    )


def _from_the_end(bound: Any, total: Any) -> int | None:
    """``bound`` as a negative number, if its distance to the end is known."""
    distance = total - bound
    return -distance if isinstance(distance, int) and distance > 0 else None


def _constant_bound(bound: Any, total: Any) -> Any:
    """A number with the effect of ``bound`` on an axis of size ``total``."""
    if isinstance(bound, (int, np.integer)):
        return int(bound)
    if bound == total:
        return _END
    distance = _from_the_end(bound, total)
    if distance is not None:
        return distance
    # Bounds outside of the axis have the effect of its ends.
    if total in _operands(bound, "min"):
        others = [size for size in _operands(bound, "min") if size != total]
        if len(others) == 1 and isinstance(others[0], int) and others[0] >= 0:
            return others[0]
    if 0 in _operands(bound, "max"):
        others = [size for size in _operands(bound, "max") if size != 0]
        if len(others) == 1:
            distance = _from_the_end(others[0], total)
            if distance is not None:
                return distance
    return bound


def _constant_end(start: Any, end: Any, total: Any) -> Any:
    """A number with the effect of ``end`` in a slice that begins at ``start``."""
    size = end - start
    if 0 in _operands(size, "max"):
        # An end before the start selects nothing, as a size of 0 does.
        others = [operand for operand in _operands(size, "max") if operand != 0]
        if len(others) == 1:
            bound = _constant_bound(start + others[0], total)
            if isinstance(bound, int):
                return bound
    return _constant_bound(end, total)


def cut_at_window(start: Any, size: Any, total: Any) -> tuple[Any, Any, Any] | None:
    """A part of an axis that has the window nearest to ``start`` at one of its ends.

    ``x[3]`` is the last entry of ``x[:4]``, also if ``x`` has fewer entries, and
    ``x[-2]`` is the first one of ``x[-2:]``. Constants describe such parts for every
    size of ``x``. The result is the start and the end of the part, and the start of the
    window in it. It is None for a window that is not near an end.
    """
    if not isinstance(size, int):
        return None
    if isinstance(start, int) and start >= 0:
        end = core.min_dim(start + size, total)
        return 0, end, end - size
    distance = total - start
    if isinstance(distance, int) and distance >= size:
        return core.max_dim(start, 0), total, 0
    return None


def end_of_steps(start: Any, step: int, count: Any, total: Any) -> Any:
    """A bound for ``count`` entries with a distance of ``step``, from ``start`` on."""
    end = start + step * count
    if is_at_most(total, end):
        return total
    # JAX divides by ``step`` to count the entries of ``x[start:bound:step]``.
    operands = _operands(count, "floordiv")
    if operands and operands[1] == step:
        bound = operands[0] - step + 1 + start
        if isinstance(_constant_bound(bound, total), int):
            return bound
    return end


def emit_slice(
    ctx: LoweringContextProtocol,
    x: ir.Value,
    shape: Sequence[Any],
    starts: Sequence[Any],
    ends: Sequence[Any],
    steps: Sequence[int] | None = None,
    *,
    result_shape: Sequence[Any],
) -> ir.Value:
    """Slice ``x`` between bounds that are numbers or symbolic sizes."""
    if steps is None:
        steps = [1] * len(shape)
    axes = [
        axis
        for axis, (total, start, end, step) in enumerate(
            zip(shape, starts, ends, steps, strict=True)
        )
        if not (isinstance(start, int) and start == 0 and end == total and step == 1)
    ]
    if not axes:
        return x
    first = [_constant_bound(starts[axis], shape[axis]) for axis in axes]
    last = [_constant_end(starts[axis], ends[axis], shape[axis]) for axis in axes]
    inputs = [
        x,
        _lower_i64_vector(ctx, first, "slice_starts"),
        _lower_i64_vector(ctx, last, "slice_ends"),
        _const_i64(ctx, axes, "slice_axes"),
    ]
    if any(steps[axis] != 1 for axis in axes):
        inputs.append(_const_i64(ctx, [steps[axis] for axis in axes], "slice_steps"))
    return _builder_op(
        ctx,
        "Slice",
        inputs,
        name_hint="slice_out",
        dtype=x.dtype,
        shape=result_shape,
    )
