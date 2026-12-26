# jax2onnx/plugins/jax/lax/_positions.py

"""Positions at which a program reads an array.

``x[i]`` of JAX counts a negative position from the end, and reads the nearest
element for a position outside of the array. ``Gather`` and ``GatherND`` also count
from the end, but ONNX Runtime reports an error for a position outside. Positions
that may lie outside are therefore moved into the array.
"""

from __future__ import annotations

from collections.abc import Container, Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import reduce
from typing import Any, Final, NamedTuple

import jax.numpy as jnp
from jax.lax import GatherScatterMode
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn, fresh_var_like
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.lax._index_utils import (
    _builder_op,
    _const_i64,
    _lower_i64_vector,
)
from jax2onnx.plugins.jax.lax._slice_bounds import is_at_most

_ARRANGE: Final[frozenset[str]] = frozenset(
    {"Expand", "Identity", "Reshape", "Squeeze", "Transpose", "Unsqueeze"}
)
# The results are some of the numbers in the first input.
_SELECT: Final[frozenset[str]] = _ARRANGE | {
    "Gather",
    "GatherElements",
    "GatherND",
    "Slice",
}
# Longer calculations are not followed.
_MAX_NODES: Final[int] = 64


class _Numbers(NamedTuple):
    """What the graph shows about the integers in a tensor."""

    low: int
    high: int
    # A symbolic size that is larger than all of them.
    size: str | None = None


# No axis is longer.
_POSITIONS: Final[_Numbers] = _Numbers(0, 2**31 - 1)


def _constant(value: ir.Value | None) -> np.ndarray[Any, Any] | None:
    tensor = None if value is None else ir.convenience.get_const_tensor(value)
    return None if tensor is None else tensor.numpy()


def _all_numbers(dtype: ir.DataType) -> _Numbers:
    if dtype == ir.DataType.BOOL:
        return _Numbers(0, 1)
    limits = jnp.iinfo(dtype.numpy())
    return _Numbers(int(limits.min), int(limits.max))


def _together(parts: Iterable[_Numbers]) -> _Numbers:
    found = list(parts)
    sizes = {part.size for part in found}
    return _Numbers(
        min(part.low for part in found),
        max(part.high for part in found),
        sizes.pop() if len(sizes) == 1 else None,
    )


def _larger(a: _Numbers, b: _Numbers) -> _Numbers:
    return _Numbers(max(a.low, b.low), max(a.high, b.high))


def _smaller(a: _Numbers, b: _Numbers) -> _Numbers:
    return _Numbers(min(a.low, b.low), min(a.high, b.high), a.size or b.size)


def _positions_on(size: int | ir.SymbolicDim) -> _Numbers:
    if isinstance(size, int):
        return _Numbers(0, max(size - 1, 0))
    return _POSITIONS._replace(size=size.value)


def _numbers(value: ir.Value | None, nodes: Iterator[int]) -> _Numbers | None:
    """What the graph shows about ``value``. None if it does not hold integers.

    ``nodes`` has an entry for each node that can still be looked at.
    """
    if value is None or value.dtype is None:
        return None
    if not (value.dtype.is_integer() or value.dtype == ir.DataType.BOOL):
        return None
    constant = _constant(value)
    if constant is not None and constant.size:
        return _Numbers(int(constant.min()), int(constant.max()))
    possible = _all_numbers(value.dtype)
    found = _calculated(value, nodes)
    # Other numbers wrap around.
    fits = found and possible.low <= found.low and found.high <= possible.high
    return found if fits else possible


def _calculated(value: ir.Value, nodes: Iterator[int]) -> _Numbers | None:
    node = value.producer()
    if node is None or next(nodes, None) is None:
        return None

    def of(operands: Sequence[ir.Value | None]) -> list[_Numbers]:
        found = [_numbers(operand, nodes) for operand in operands]
        known = [numbers for numbers in found if numbers is not None]
        return known if len(known) == len(found) else []

    operands = node.inputs
    if node.op_type in _SELECT or node.op_type == "Cast":
        return next(iter(of(operands[:1])), None)
    if node.op_type in ("Concat", "Where"):
        parts = of(operands if node.op_type == "Concat" else operands[1:])
        return _together(parts) if parts else None
    if node.op_type in ("Max", "Min"):
        parts = of(operands)
        choose = _larger if node.op_type == "Max" else _smaller
        return reduce(choose, parts) if parts else None
    if node.op_type == "Clip" and len(parts := of(operands)) == 3:
        return _smaller(_larger(parts[0], parts[1]), parts[2])
    if node.op_type in ("Div", "Mod") and len(parts := of(operands)) == 2:
        number, divisor = parts
        if divisor.low <= 0 or node.attributes.get_int("fmod", 0) != 0:
            return None
        if node.op_type == "Mod":
            return _Numbers(0, divisor.high - 1)
        if number.low < 0:
            return None
        return _Numbers(number.low // divisor.high, number.high // divisor.low)
    if node.op_type == "Range" and value.shape is not None:
        start, _, step = map(_constant, operands)
        if start is not None and step is not None and start == 0 and step == 1:
            return _positions_on(value.shape[0])
    axis = {"ArgMax": 0, "ArgMin": 0, "TopK": -1}.get(node.op_type)
    counted = operands[0].shape if axis is not None and operands[0] else None
    if axis is None or counted is None or value is not node.outputs[-1]:
        return None
    return _positions_on(counted[node.attributes.get_int("axis", axis)])


def is_never_negative(value: ir.Value) -> bool:
    """Whether the graph shows that ``value`` holds only integers from zero on."""
    numbers = _numbers(value, iter(range(_MAX_NODES)))
    return numbers is not None and numbers.low >= 0


def _are_between(value: ir.Value, lowest: Any, size: Any) -> bool:
    """Whether the graph shows that ``lowest <= value < size`` holds."""
    numbers = _numbers(value, iter(range(_MAX_NODES)))
    if numbers is None or not is_at_most(lowest, numbers.low):
        return False
    return numbers.size == str(size) or is_at_most(numbers.high, size - 1)


def _counted_from_the_end(
    ctx: LoweringContextProtocol, value: ir.Value, size: Any
) -> tuple[ir.Value, ir.Value] | None:
    """Return ``i`` and ``size`` if ``value`` is ``where(i < 0, i + size, i)``."""
    choice = value.producer()
    if choice is None or choice.op_type != "Where":
        return None
    if value.dtype not in (ir.DataType.INT32, ir.DataType.INT64):
        return None
    condition, moved, positions = choice.inputs
    test = None if condition is None else condition.producer()
    addition = None if moved is None else moved.producer()
    if test is None or addition is None or positions is None:
        return None
    if (test.op_type, addition.op_type) != ("Less", "Add"):
        return None
    zero, added = _constant(test.inputs[1]), addition.inputs[1]
    if test.inputs[0] is not positions or addition.inputs[0] is not positions:
        return None
    if zero is None or zero.any() or added is None or added.shape is None:
        return None
    if added.shape.rank() != 0:
        return None
    number = _constant(added)
    known = ctx.known_integers(added) if number is None else tuple(number.reshape(-1))
    return (positions, added) if known == (size,) else None


class _Column(NamedTuple):
    """Positions on one axis, and how they were calculated."""

    # The program took ``numbers``. Negative ones count from the end if ``wraps``.
    numbers: ir.Value
    wraps: bool
    # The scalar size of the axis, if the program added it to negative numbers.
    size: ir.Value | None
    # The nodes that arranged the numbers afterwards.
    arrangement: tuple[ir.Node, ...]


def _column(ctx: LoweringContextProtocol, positions: ir.Value, size: Any) -> _Column:
    source, arrangement = positions, []
    while (node := source.producer()) is not None and node.op_type in _ARRANGE:
        if node.inputs[0] is None:
            break
        arrangement.append(node)
        source = node.inputs[0]
    counted = _counted_from_the_end(ctx, source, size)
    if node is not None and node.op_type == "Cast" and node.inputs[0] is not None:
        # JAX makes INT64 positions smaller afterwards. Large ones wrap around.
        before = _counted_from_the_end(ctx, node.inputs[0], size)
        if before is not None and _are_between(before[0], -size, size):
            arrangement.append(node)
            source, counted = node.inputs[0], before
    numbers, added = (source, None) if counted is None else counted
    return _Column(numbers, counted is not None, added, tuple(reversed(arrangement)))


def _columns(positions: ir.Value, count: int) -> tuple[ir.Value, ...] | None:
    """The positions on each axis, if ``positions`` joins them to rows."""
    if count == 1:
        return (positions,)
    join = positions.producer()
    if join is None or join.op_type != "Concat" or len(join.inputs) != count:
        return None
    columns = tuple(column for column in join.inputs if column is not None)
    shapes = [column.shape for column in columns if column.shape is not None]
    # A join along another axis adds rows.
    axis = join.attributes.get_int("axis")
    if len(shapes) != count or any(
        axis not in (-1, len(shape) - 1) or shape[-1] != 1 for shape in shapes
    ):
        return None
    return columns


def are_given(positions: ir.Value) -> bool:
    """Whether the model takes ``positions`` as an input and does not compute them."""
    open_values: list[ir.Value | None] = [positions]
    for _ in range(_MAX_NODES):
        if not open_values:
            return True
        value = open_values.pop()
        node = None if value is None else value.producer()
        if node is None or _constant(value) is not None:
            continue
        if node.op_type == "Concat":
            open_values.extend(node.inputs)
        elif node.op_type in _SELECT or node.op_type == "Cast":
            open_values.append(node.inputs[0])
        else:
            return False
    return False


def lie_on_axis(positions: ir.Value, size: Any) -> bool:
    """Whether the graph shows that ``positions``, counted from either end, exist."""
    return _are_between(positions, -size, size)


def are_valid(
    ctx: LoweringContextProtocol, positions: ir.Value, sizes: Sequence[Any]
) -> bool:
    """Whether the graph shows that all rows of ``positions`` lie in an array.

    The last axis of ``positions`` has an entry for each axis of the array that is
    used, and ``sizes`` are the sizes of these axes.
    """
    columns = _columns(positions, len(sizes))
    if columns is None:
        return all(_are_between(positions, 0, size) for size in sizes)
    for column, size in zip(columns, sizes, strict=True):
        found = _column(ctx, column, size)
        if not _are_between(found.numbers, -size if found.wraps else 0, size):
            return False
    return True


def _repeated(
    ctx: LoweringContextProtocol, node: ir.Node, inputs: Sequence[ir.Value | None]
) -> ir.Value:
    """The result of ``node`` for other inputs of the same shapes."""
    (before,) = node.outputs
    first = inputs[0]
    assert first is not None
    result = ir.Value(
        name=ctx.fresh_name("positions"),
        type=before.type if node.op_type == "Cast" else first.type,
        shape=before.shape,
    )
    return ctx.builder.op(node.op_type, inputs, dict(node.attributes), output=result)


def _limits(
    ctx: LoweringContextProtocol, numbers: Sequence[Any], positions: ir.Value
) -> ir.Value:
    """Numbers, which can contain symbolic sizes, for a comparison with ``positions``.

    One number becomes a scalar.
    """
    dtype = positions.dtype
    assert dtype is not None
    shape = (len(numbers),) if len(numbers) > 1 else ()
    if all(isinstance(number, int) for number in numbers):
        return ctx.builder.add_initializer_from_array(
            name=ctx.fresh_name("position_limits"),
            array=np.asarray(numbers, dtype=dtype.numpy()).reshape(shape),
        )
    limits = _lower_i64_vector(ctx, numbers, "position_limits")
    if not shape:
        limits = _builder_op(
            ctx,
            "Squeeze",
            [limits, _const_i64(ctx, [0], "position_limits_axis")],
            name_hint="position_limits",
            dtype=ir.DataType.INT64,
            shape=shape,
        )
    if dtype == ir.DataType.INT64:
        return limits
    return _builder_op(
        ctx,
        "Cast",
        [limits],
        name_hint="position_limits",
        dtype=dtype,
        shape=shape,
        attributes={"to": int(dtype)},
    )


def _emit(
    ctx: LoweringContextProtocol,
    op_type: str,
    inputs: Sequence[ir.Value],
    shape: ir.Shape | None,
) -> ir.Value:
    nearest = ir.Value(name=ctx.fresh_name("nearest"), type=inputs[0].type, shape=shape)
    return ctx.builder.op(op_type, inputs, output=nearest)


def _moved(ctx: LoweringContextProtocol, column: _Column, size: Any) -> ir.Value:
    """The nearest positions in the array, or ``column.numbers`` if all exist."""
    numbers, wraps, added, _ = column
    if _are_between(numbers, -size if wraps else 0, size):
        return numbers
    if added is None or isinstance(size, int):
        limits = [
            _limits(ctx, [number], numbers)
            for number in (-size if wraps else 0, size - 1)
        ]
    else:
        scalar = ir.Shape(())
        one = _limits(ctx, [1], numbers)
        limits = [
            _emit(ctx, "Neg", [added], scalar),
            _emit(ctx, "Sub", [added, one], scalar),
        ]
    return _emit(ctx, "Clip", [numbers, *limits], numbers.shape)


def _arranged(
    ctx: LoweringContextProtocol, column: _Column, value: ir.Value
) -> ir.Value:
    """Arrange ``value``, which has an entry for each of ``column.numbers``."""
    for node in column.arrangement:
        if node.op_type != "Cast" or value.dtype != ir.DataType.BOOL:
            value = _repeated(ctx, node, [value, *node.inputs[1:]])
    return value


def _on_axis(ctx: LoweringContextProtocol, positions: ir.Value, size: Any) -> ir.Value:
    """``positions`` on one axis, moved into the array."""
    column = _column(ctx, positions, size)
    nearest = _moved(ctx, column, size)
    if nearest is column.numbers and not column.wraps:
        return positions
    return _arranged(ctx, column, nearest)


def marked_positions(
    ctx: LoweringContextProtocol, positions: ir.Value, size: Any
) -> tuple[ir.Value, ir.Value | None]:
    """Move INT32 or INT64 positions on one axis into the array.

    The second result marks the positions that exist, or is None if all of them do.
    """
    column = _column(ctx, positions, size)
    nearest = _moved(ctx, column, size)
    if nearest is column.numbers:
        return _on_axis(ctx, positions, size), None
    exists = _builder_op(
        ctx,
        "Equal",
        [column.numbers, nearest],
        name_hint="position_exists",
        dtype=ir.DataType.BOOL,
    )
    exists.shape = nearest.shape
    return _arranged(ctx, column, nearest), _arranged(ctx, column, exists)


def nearest_positions(
    ctx: LoweringContextProtocol, positions: ir.Value, sizes: Sequence[Any]
) -> ir.Value:
    """Move rows of INT32 or INT64 positions into an array, as for ``are_valid``."""
    columns = _columns(positions, len(sizes))
    if columns is not None:
        moved = [
            _on_axis(ctx, column, size)
            for column, size in zip(columns, sizes, strict=True)
        ]
        if len(moved) == 1:
            return moved[0]
        join = positions.producer()
        assert join is not None
        unchanged = all(new is old for new, old in zip(moved, columns, strict=True))
        return positions if unchanged else _repeated(ctx, join, moved)
    if all(_are_between(positions, 0, size) for size in sizes):
        return positions
    for op_type, limits in (
        ("Max", [0] * len(sizes)),
        ("Min", [size - 1 for size in sizes]),
    ):
        limit = _limits(ctx, limits, positions)
        positions = _emit(ctx, op_type, [positions, limit], positions.shape)
    return positions


def _joined(ctx: LoweringContextProtocol, columns: Sequence[ir.Value]) -> ir.Value:
    if len(columns) == 1:
        return columns[0]
    shape = columns[0].shape
    assert shape is not None
    rows = _builder_op(
        ctx,
        "Concat",
        columns,
        name_hint="window_starts",
        dtype=columns[0].dtype,
        attributes={"axis": len(shape) - 1},
    )
    rows.shape = ir.Shape([*shape[:-1], len(columns)])
    return rows


def common_starts(ctx: LoweringContextProtocol, eqn: JaxprEqn) -> dict[int, Any]:
    """The axes on which all windows that ``eqn`` reads start at the same position."""
    named = tuple(eqn.params["dimension_numbers"].start_index_map)
    steps = ctx.known_steps(eqn.invars[1])
    if steps is None:
        columns = _columns(ctx.require_value_for_var(eqn.invars[1]), len(named))
        found = [ctx.known_steps(column) for column in columns or ()]
        steps_of_axes = [
            None if entry is None or len(entry) != 1 else entry[0] for entry in found
        ]
    else:
        steps_of_axes = list(steps)
    if len(steps_of_axes) != len(named):
        return {}
    return {
        axis: entry.first
        for axis, entry in zip(named, steps_of_axes, strict=True)
        if entry is not None and entry.step == 0
    }


def without_axes(
    ctx: LoweringContextProtocol, eqn: JaxprEqn, axes: Container[int]
) -> JaxprEqn | None:
    """``eqn``, which reads windows, with starts for the other axes only.

    The windows then have to cover ``axes`` completely. The result is None if the graph
    does not show the starts on each axis.
    """
    operand, indices = eqn.invars
    numbers = eqn.params["dimension_numbers"]
    named = tuple(numbers.start_index_map)
    places = [place for place, axis in enumerate(named) if axis not in axes]
    known = ctx.try_evaluate_const(indices)
    if known is None:
        columns = _columns(ctx.require_value_for_var(indices), len(named))
    if known is None and columns is None:
        return None
    starts = fresh_var_like(indices, shape=(*indices.aval.shape[:-1], len(places)))
    if known is not None:
        ctx.bind_const_for_var(starts, known[..., places])
    elif columns is not None:
        ctx.bind_value_for_var(starts, _joined(ctx, [columns[p] for p in places]))
    named = tuple(named[place] for place in places)
    params = {
        **eqn.params,
        "dimension_numbers": numbers._replace(start_index_map=named),
    }
    return eqn.replace(invars=[operand, starts], params=params)


def with_nearest_windows(
    ctx: LoweringContextProtocol, eqn: JaxprEqn, axes: str, sizes: Sequence[Any]
) -> JaxprEqn | None:
    """``eqn``, which reads or updates windows, with all windows inside of the array.

    ``axes`` is the dimension number that names the axes on which the positions lie,
    and ``sizes`` are the sizes of a window. The result is None if the graph does not
    show the positions on each of the axes, or if their type cannot hold every size.
    """
    operand, indices, *updates = eqn.invars
    if indices.aval.dtype not in (np.int32, np.int64):
        return None
    numbers, shape = eqn.params["dimension_numbers"], operand.aval.shape
    named = tuple(getattr(numbers, axes))
    columns = _columns(ctx.require_value_for_var(indices), len(named))
    # A window that covers an axis completely always starts at zero there.
    used = tuple(axis for axis in named if sizes[axis] != shape[axis])
    if columns is None or not used:
        return None
    moved = []
    for axis, column in zip(named, columns, strict=True):
        last = shape[axis] - sizes[axis]
        if axis not in used:
            continue
        if sizes[axis] == 1:
            column = _on_axis(ctx, column, shape[axis])
        elif not _are_between(column, 0, last + 1):
            limits = [_limits(ctx, [limit], column) for limit in (0, last)]
            column = _emit(ctx, "Clip", [column, *limits], column.shape)
        moved.append(column)
    starts = fresh_var_like(indices, shape=(*indices.aval.shape[:-1], len(used)))
    ctx.bind_value_for_var(starts, _joined(ctx, moved))
    params = {
        **eqn.params,
        "dimension_numbers": numbers._replace(**{axes: used}),
        "mode": GatherScatterMode.PROMISE_IN_BOUNDS,
    }
    return eqn.replace(invars=[operand, starts, *updates], params=params)


# Whether a lowering moved the positions of its own reads and updates before.
_ARE_VALID: ContextVar[bool] = ContextVar("jax2onnx_valid_positions", default=False)


@contextmanager
def with_valid_positions() -> Iterator[None]:
    """Trust the positions of all reads and updates that are lowered inside."""
    token = _ARE_VALID.set(True)
    try:
        yield
    finally:
        _ARE_VALID.reset(token)


def have_valid_positions() -> bool:
    return _ARE_VALID.get()
