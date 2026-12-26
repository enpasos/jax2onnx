# jax2onnx/converter/index_calculations.py

"""Index calculations that need no input of the model.

JAX normalizes the indices of ``x[indices]`` with several operations, also when
``indices`` is a constant. The conversion calculates their results, so that the
operator that selects or writes the values can store the final indices.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import itertools
import math
import operator
from typing import Any, Final, NamedTuple

import jax
from jax import core
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import JaxprEqn, as_weakly_typed

# Larger results stay operations, unless an operand is as large.
_MAX_RESULT_SIZE: Final[int] = 4_096


def _elementwise(function: Callable[..., Any]) -> Callable[..., Any]:
    return lambda eqn, *operands: function(*operands)


def _reshape(eqn: JaxprEqn, x: np.ndarray) -> Any:
    if eqn.params.get("dimensions") is not None and eqn.primitive.name == "reshape":
        raise NotImplementedError("a reshape that also permutes the axes")
    return x.reshape(eqn.outvars[0].aval.shape)


def _broadcast(eqn: JaxprEqn, x: np.ndarray) -> Any:
    shape = eqn.outvars[0].aval.shape
    aligned = [1] * len(shape)
    for axis, size in zip(eqn.params["broadcast_dimensions"], x.shape, strict=True):
        aligned[axis] = size
    return np.broadcast_to(x.reshape(aligned), shape)


def _iota(eqn: JaxprEqn) -> Any:
    aval, dimension = eqn.outvars[0].aval, eqn.params["dimension"]
    aligned = [1] * aval.ndim
    aligned[dimension] = -1
    numbers = np.arange(aval.shape[dimension], dtype=aval.dtype).reshape(aligned)
    return np.broadcast_to(numbers, aval.shape)


def _select(eqn: JaxprEqn, which: np.ndarray, *cases: np.ndarray) -> Any:
    if which.dtype != np.bool_:
        raise NotImplementedError("a selection among more than two arrays")
    return np.where(which, cases[1], cases[0])


def _slice(eqn: JaxprEqn, x: np.ndarray) -> Any:
    starts, limits = eqn.params["start_indices"], eqn.params["limit_indices"]
    steps = eqn.params["strides"] or (1,) * x.ndim
    return x[tuple(map(slice, starts, limits, steps))]


_CALCULATIONS: Final[dict[str, Callable[..., Any]]] = {
    "add": _elementwise(np.add),
    "sub": _elementwise(np.subtract),
    "mul": _elementwise(np.multiply),
    "neg": _elementwise(np.negative),
    "max": _elementwise(np.maximum),
    "min": _elementwise(np.minimum),
    "lt": _elementwise(np.less),
    "le": _elementwise(np.less_equal),
    "gt": _elementwise(np.greater),
    "ge": _elementwise(np.greater_equal),
    "eq": _elementwise(np.equal),
    "ne": _elementwise(np.not_equal),
    "and": _elementwise(np.bitwise_and),
    "or": _elementwise(np.bitwise_or),
    "not": _elementwise(np.bitwise_not),
    "select_n": _select,
    "convert_element_type": lambda eqn, x: x.astype(eqn.outvars[0].aval.dtype),
    "copy": _elementwise(np.asarray),
    "copy_p": _elementwise(np.asarray),
    "iota": _iota,
    "reshape": _reshape,
    "squeeze": _reshape,
    "broadcast_in_dim": _broadcast,
    "concatenate": lambda eqn, *xs: np.concatenate(xs, eqn.params["dimension"]),
    "transpose": lambda eqn, x: x.transpose(eqn.params["permutation"]),
    "rev": lambda eqn, x: np.flip(x, eqn.params["dimensions"]),
    "slice": _slice,
}
# JAX calculates these itself: NumPy has other rules for them, or no counterpart.
_CALCULATIONS_OF_JAX: Final[frozenset[str]] = frozenset(
    """
    abs argmax argmin clamp cummax cummin cumprod cumsum div dynamic_slice
    dynamic_update_slice gather pad reduce_and reduce_max reduce_min reduce_or
    reduce_prod reduce_sum rem scatter scatter-add shift_left
    shift_right_arithmetic shift_right_logical sign sort split stack tile unstack
    xor

    jax.numpy.abs jax.numpy.add jax.numpy.arange jax.numpy.argmax jax.numpy.argmin
    jax.numpy.clip jax.numpy.concatenate jax.numpy.cumsum jax.numpy.floor_divide
    jax.numpy.maximum jax.numpy.minimum jax.numpy.moveaxis jax.numpy.pad
    jax.numpy.power jax.numpy.reshape jax.numpy.sort jax.numpy.split
    jax.numpy.squeeze jax.numpy.stack jax.numpy.sum jax.numpy.take jax.numpy.tile
    jax.numpy.transpose jax.numpy.unstack jax.numpy.where
    """.split()
)
# These move or compare numbers, so floating-point operands need no arithmetic.
_EXACT: Final[frozenset[str]] = frozenset(
    """
    broadcast_in_dim concatenate copy copy_p eq ge gt le lt ne reshape rev select_n
    slice squeeze transpose
    """.split()
)


def is_index_calculation(eqn: JaxprEqn) -> bool:
    """Whether ``eqn`` yields numbers of a known, moderate count.

    These are integers and truth values. Floating-point numbers count only while
    they are moved and compared, as ``jnp.tril_indices`` does.
    """
    name = eqn.primitive.name
    if name not in _CALCULATIONS and name not in _CALCULATIONS_OF_JAX:
        return False
    limit, kinds = _MAX_RESULT_SIZE, set()
    for atom in (*eqn.invars, *eqn.outvars):
        aval = atom.aval
        # The kind "V" are types of JAX, such as keys and bfloat16.
        if not hasattr(aval, "dtype") or not isinstance(aval.dtype, np.dtype):
            return False
        if not all(isinstance(size, int) for size in aval.shape):
            return False
        kinds.add(aval.dtype.kind)
    if not kinds <= {"b", "i", "u"}:
        return (
            name in _EXACT
            and kinds <= {"b", "i", "u", "f"}
            and all(atom.aval.size <= limit for atom in (*eqn.invars, *eqn.outvars))
        )
    limit = max(limit, *(atom.aval.size for atom in eqn.invars), 0)
    return bool(sum(var.aval.size for var in eqn.outvars) <= limit)


def _calculate_with_jax(eqn: JaxprEqn, operands: Sequence[np.ndarray]) -> list[Any]:
    # Some functions choose the type of their result by this setting: the sum of
    # INT32 numbers is INT64 with it, and INT32 without it.
    has_long = any(
        atom.aval.dtype.itemsize == 8 for atom in (*eqn.invars, *eqn.outvars)
    )
    with jax.ensure_compile_time_eval(), jax.enable_x64(has_long):
        # An operand like the 1 in ``jnp.maximum(x, 1)`` takes the type of the other.
        arrays = (
            (
                as_weakly_typed(jnp.asarray(operand))
                if atom.aval.weak_type
                else jnp.asarray(operand)
            )
            for atom, operand in zip(eqn.invars, operands, strict=True)
        )
        results = eqn.primitive.bind(*arrays, **eqn.params)
        return list(jax.tree.leaves(results))


def calculate(
    eqn: JaxprEqn, operands: Sequence[np.ndarray]
) -> tuple[np.ndarray, ...] | None:
    """The results of an index calculation, or ``None`` for an unusual form of it.

    The model then calculates them.
    """
    function = _CALCULATIONS.get(eqn.primitive.name)
    try:
        if function is None:
            results = _calculate_with_jax(eqn, operands)
        else:
            with np.errstate(over="ignore"):
                results = [function(eqn, *operands)]
    except NotImplementedError:
        return None
    arrays: tuple[np.ndarray, ...] = tuple(np.asarray(result) for result in results)
    for array, var in zip(arrays, eqn.outvars, strict=True):
        if (array.shape, array.dtype) != (var.aval.shape, var.aval.dtype):
            return None
    return arrays


# An index has one entry for each axis.
MAX_INDEX_ENTRIES: Final[int] = 32

# These also accept the symbolic sizes of JAX.
_SIZE_CALCULATIONS: Final[dict[str, Callable[..., Any]]] = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "neg": operator.neg,
    "max": core.max_dim,
    "min": core.min_dim,
    "jax.numpy.add": operator.add,
    "jax.numpy.maximum": core.max_dim,
    "jax.numpy.minimum": core.min_dim,
}
_KEEP_SIZES: Final[frozenset[str]] = frozenset(
    "broadcast_in_dim convert_element_type copy copy_p reshape squeeze".split()
)
_JOIN_SIZES: Final[frozenset[str]] = frozenset(
    "concatenate jax.numpy.concatenate jax.numpy.stack stack".split()
)


def _can_hold_sizes(atoms: Sequence[Any]) -> bool:
    """Whether these are integers in which the size of an array does not overflow."""
    return all(atom.aval.dtype in (np.int32, np.int64) for atom in atoms)


def calculate_sizes(
    eqn: JaxprEqn, known: Callable[[Any], tuple[Any, ...] | None]
) -> tuple[Any, ...] | None:
    """The integers that ``eqn`` calculates from the sizes of symbolic axes.

    ``known`` returns the entries of an operand, in order. The result is None if
    ``eqn`` depends on something else, or for an array that is not an index.
    """
    name = eqn.primitive.name
    if name == "dim_as_value":
        return (eqn.params["dim"],)
    is_kept = name in _KEEP_SIZES or name in _JOIN_SIZES
    is_choice = name == "select_n" and eqn.invars[0].aval.dtype == np.bool_
    if not (is_kept or is_choice or name in _SIZE_CALCULATIONS):
        return None
    if not _can_hold_sizes((*eqn.invars[is_choice:], *eqn.outvars)):
        return None
    operands = []
    for atom in eqn.invars:
        entries = known(atom)
        if entries is None:
            return None
        operands.append(entries)
    shape = eqn.outvars[0].aval.shape
    if not all(isinstance(size, int) for size in shape):
        return None
    count, given = math.prod(shape), sum(len(entries) for entries in operands)
    if not 0 < count <= MAX_INDEX_ENTRIES:
        return None
    if is_kept and given > 1:
        # One long axis, so that joined entries stay in order.
        is_index = count == max((1, *shape)) == given
        return tuple(itertools.chain(*operands)) if is_index else None
    if any(len(entries) not in (1, count) for entries in operands):
        return None
    rows = zip(
        *(entries * (count // len(entries)) for entries in operands), strict=True
    )
    if is_choice:
        return tuple(cases[bool(which)] for which, *cases in rows)
    if is_kept:
        return tuple(entry for (entry,) in rows)
    return tuple(_SIZE_CALCULATIONS[name](*row) for row in rows)


class Steps(NamedTuple):
    """Integers that grow evenly along one axis: ``first + step * position``.

    They are the same along the other axes. ``first`` can contain symbolic sizes.
    """

    axis: int
    first: Any
    step: int


def _steps_of_line(numbers: np.ndarray) -> Steps | None:
    axes = [axis for axis in range(numbers.ndim) if np.any(np.diff(numbers, axis=axis))]
    if numbers.size == 0 or len(axes) > 1:
        return None
    axis = axes[0] if axes else 0
    line = np.moveaxis(numbers, axis, 0).reshape(numbers.shape[axis], -1)[:, 0]
    distances = np.unique(np.diff(line))
    if len(distances) > 1:
        return None
    return Steps(axis, int(line[0]), int(distances[0]) if len(distances) else 0)


def steps_of_constant(array: np.ndarray) -> tuple[Steps, ...] | None:
    """How the entries of a constant grow, if they do so evenly.

    The result has one entry for each entry of the last axis, or a single one for a
    vector.
    """
    if array.ndim == 0 or array.dtype.kind != "i" or array.size > _MAX_RESULT_SIZE:
        return None
    lines = [array] if array.ndim == 1 else list(np.moveaxis(array, -1, 0))
    steps = [_steps_of_line(line) for line in lines[: MAX_INDEX_ENTRIES + 1]]
    if len(steps) > MAX_INDEX_ENTRIES:
        return None
    known = tuple(entry for entry in steps if entry is not None)
    return known if len(known) == len(steps) else None


def _combined(name: str, left: Steps, right: Steps) -> Steps | None:
    if left.step and right.step and left.axis != right.axis:
        return None
    axis = left.axis if left.step else right.axis
    if name == "mul":
        factor, steps = (left, right) if right.step else (right, left)
        if factor.step or not isinstance(factor.first, int):
            return None
        return Steps(axis, steps.first * factor.first, steps.step * factor.first)
    sign = -1 if name == "sub" else 1
    return Steps(axis, left.first + sign * right.first, left.step + sign * right.step)


_STEP_CALCULATIONS: Final[frozenset[str]] = frozenset(
    """
    add broadcast_in_dim concatenate convert_element_type copy copy_p iota mul rev sub
    """.split()
)


def calculate_steps(
    eqn: JaxprEqn,
    known_steps: Callable[[Any], tuple[Steps, ...] | None],
    known_integers: Callable[[Any], tuple[Any, ...] | None],
) -> tuple[Steps, ...] | None:
    """How the integers of ``eqn`` grow, if they do so evenly.

    JAX calculates such positions for ``x[1::2]`` if the size of ``x`` is symbolic. The
    result has one entry for the whole array, or one for each entry of its last axis.
    """
    name = eqn.primitive.name
    if name not in _STEP_CALCULATIONS:
        return None
    if not _can_hold_sizes((*eqn.invars, *eqn.outvars)):
        return None
    result = eqn.outvars[0].aval
    if name == "iota":
        return (Steps(eqn.params["dimension"], 0, 1),)
    operands: list[Steps] = []
    for atom in eqn.invars:
        numbers = known_steps(atom)
        if numbers is None and (integers := known_integers(atom)) is not None:
            numbers = tuple(Steps(0, integer, 0) for integer in integers)
        if numbers is None or len(numbers) != 1:
            return None
        operands.extend(numbers)
    if name == "concatenate":
        is_joined = eqn.params["dimension"] == result.ndim - 1 and all(
            atom.aval.shape[-1] == 1 for atom in eqn.invars
        )
        return tuple(operands) if is_joined else None
    steps = operands[0]
    if name == "rev" and steps.axis in eqn.params["dimensions"]:
        last = steps.first + steps.step * (result.shape[steps.axis] - 1)
        steps = Steps(steps.axis, last, -steps.step)
    elif name == "broadcast_in_dim" and steps.step:
        axis = eqn.params["broadcast_dimensions"][steps.axis]
        if eqn.invars[0].aval.shape[steps.axis] != result.shape[axis]:
            return None
        steps = steps._replace(axis=axis)
    elif len(operands) == 2:
        combined = _combined(name, *operands)
        return None if combined is None else (combined,)
    return (steps,)
