# jax2onnx/converter/source_names.py

"""Find the names that a Python program gives to its arrays and modules.

Tracing replaces the weights of a model by anonymous constants, but it keeps the
array objects. Their names are recovered from the exported callable: the path
from the callable to the array, such as ``layers.0.kernel`` for a Flax NNX model
or ``params.dense.bias`` for a function that reads the variable ``params``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
import dis
import functools
import inspect
from types import CodeType, FunctionType, MethodType, ModuleType
from typing import Any, Final, TypeAlias

import jax
import numpy as np
from jax.tree_util import tree_flatten_with_path

from jax2onnx._compat.jax import Tracer
from jax2onnx.plugins._optional_libraries import is_usable

from .pytree_io import path_name

_Child: TypeAlias = tuple[str, object]
_Memory: TypeAlias = tuple[int, tuple[int, ...], tuple[int, ...], str]

# Functions of these packages do not hold the arrays of a model themselves.
_LIBRARIES: Final[frozenset[str]] = frozenset(
    {"builtins", "equinox", "flax", "functools", "jax", "jax2onnx", "jaxlib", "numpy"}
)
_LEAF_TYPES: Final[tuple[type, ...]] = (
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    type,
    type(None),
    np.dtype,
    np.generic,
    ModuleType,
)
# A model has far fewer parts; the limits bound the search through large objects
# and through the functions of a library that is not listed above.
_MAX_OBJECTS: Final[int] = 200_000
_MAX_FUNCTIONS: Final[int] = 2_000
_MAX_ITEMS: Final[int] = 10_000


def _memory(array: np.ndarray) -> _Memory:
    """Identify an array by its data: JAX captures a view of a NumPy array."""
    address = array.__array_interface__["data"][0]
    return address, array.shape, array.strides, array.dtype.str


def _is_conversion(array: np.ndarray, converted: np.ndarray) -> bool:
    return np.array_equal(array.astype(converted.dtype), converted)


def _global_names(code: CodeType) -> Iterator[str]:
    """Names of the globals that a function and its inner functions read."""
    for instruction in dis.get_instructions(code):
        if instruction.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
            yield instruction.argval
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            yield from _global_names(constant)


def _function_children(function: FunctionType) -> Iterator[_Child]:
    code = function.__code__
    for name, cell in zip(code.co_freevars, function.__closure__ or ()):
        try:
            yield name, cell.cell_contents
        except ValueError:  # The variable has not been assigned yet.
            continue
    if function.__defaults__:
        parameters = code.co_varnames[: code.co_argcount]
        yield from zip(parameters[-len(function.__defaults__) :], function.__defaults__)
    yield from (function.__kwdefaults__ or {}).items()
    for name in dict.fromkeys(_global_names(code)):
        if name in function.__globals__:
            yield name, function.__globals__[name]


def _bound_arguments(call: functools.partial[Any]) -> Iterator[_Child]:
    try:
        parameters = list(inspect.signature(call.func).parameters)
    except (TypeError, ValueError):
        parameters = []
    for index, value in enumerate(call.args):
        yield (parameters[index] if index < len(parameters) else str(index)), value
    yield from call.keywords.items()


def _attributes(value: object) -> Mapping[str, object]:
    try:
        return vars(value)
    except TypeError:
        return {}


@functools.cache
def _flax_types() -> tuple[tuple[type, ...], tuple[type, ...], tuple[type[Any], ...]]:
    """Flax NNX variables, Flax NNX modules and Flax Linen modules."""
    if not is_usable("flax"):
        return (), (), ()
    from flax import linen, nnx

    variables = (nnx.Variable, getattr(nnx, "VariableState", nnx.Variable))
    return variables, (nnx.Pytree,), (linen.Module,)


def _children(value: object) -> Iterator[_Child]:
    """The named parts of ``value``; an empty name adds nothing to the path."""
    if isinstance(value, (list, tuple, dict)) and type(value) in (list, tuple, dict):
        if len(value) <= _MAX_ITEMS:
            items: Iterable[tuple[object, object]] = (
                value.items() if isinstance(value, dict) else enumerate(value)
            )
            yield from ((str(key), part) for key, part in items)
        return
    if isinstance(value, functools.partial):
        yield "", value.func
        yield from _bound_arguments(value)
        return
    if isinstance(value, MethodType):
        yield "", value.__self__
        yield "", value.__func__
        return
    wrapped = getattr(value, "__wrapped__", None)
    if callable(wrapped):  # For example the result of jax.vmap or jax.jit.
        yield "", wrapped
    if isinstance(value, FunctionType):
        if (value.__module__ or "").partition(".")[0] not in _LIBRARIES:
            yield from _function_children(value)
        return

    variables, nnx_module, linen_module = _flax_types()
    if isinstance(value, linen_module):
        if value.scope is not None:  # The module was bound to its variables.
            yield "", value.variables
        return
    try:
        entries = tree_flatten_with_path(value, is_leaf=lambda part: part is not value)
    except (TypeError, ValueError):  # For example keys that cannot be sorted.
        entries = ([], None)
    parts = [(path, part) for path, part in entries[0] if path]
    if parts:
        for path, part in parts:
            yield ("" if isinstance(value, variables) else path_name(path)), part
        return
    if callable(value) or isinstance(value, nnx_module):
        # An object that is not a pytree, such as a plain Python class.
        for name, part in _attributes(value).items():
            if not name.startswith("_"):
                yield name, part


class SourceNames:
    """Paths from an exported callable to its arrays and modules."""

    def __init__(self, function: Callable[..., Any]) -> None:
        # The first path is the shortest one, because the search goes level by level.
        self._paths: dict[int, str] = {id(function): ""}
        self._memory: dict[_Memory, str] = {}
        self._numpy_arrays: list[tuple[np.ndarray, str]] = []
        self._alive: list[object] = [function]
        pending: deque[tuple[tuple[str, ...], object]] = deque([((), function)])
        functions = 0
        while pending and len(self._alive) < _MAX_OBJECTS:
            path, value = pending.popleft()
            functions += isinstance(value, FunctionType)
            if isinstance(value, FunctionType) and functions > _MAX_FUNCTIONS:
                continue
            for name, part in _children(value):
                if isinstance(part, _LEAF_TYPES) or id(part) in self._paths:
                    continue
                child = (*path, name) if name else path
                self._paths[id(part)] = ".".join(child)
                self._alive.append(part)
                if isinstance(part, np.ndarray):
                    self._memory.setdefault(_memory(part), ".".join(child))
                    self._numpy_arrays.append((part, ".".join(child)))
                elif not isinstance(part, jax.Array):
                    pending.append((child, part))

    @property
    def objects(self) -> Sequence[object]:
        """The callable and the modules, variables and arrays that it holds."""
        return self._alive

    def path(self, value: object) -> str | None:
        """Path of an array or module object; None if the callable does not hold it."""
        path = self._paths.get(id(value))
        if path is None and isinstance(value, np.ndarray):
            path = self._memory.get(_memory(value))
        if path is None and isinstance(value, (np.ndarray, jax.Array)):
            path = self._converted_path(value)
        return path or None

    def _converted_path(self, value: np.ndarray | jax.Array) -> str | None:
        """Path of the only NumPy array that JAX can have converted to ``value``.

        Without x64, JAX turns a captured float64 array into a new float32 one,
        and JAX before 0.9 copies every NumPy array.
        """
        if isinstance(value, Tracer):
            return None
        candidates = [
            (array, path)
            for array, path in self._numpy_arrays
            if array.shape == value.shape
        ]
        if not candidates:
            return None
        converted = np.asarray(value)
        if converted.size < 2 or (converted == converted.flat[0]).all():
            return None  # Such an array can just as well come from somewhere else.
        matches = {
            path
            for array, path in candidates
            if _is_conversion(array.reshape(-1)[:16], converted.reshape(-1)[:16])
            and _is_conversion(array, converted)
        }
        return matches.pop() if len(matches) == 1 else None


_ACTIVE: ContextVar[SourceNames | None] = ContextVar(
    "jax2onnx_source_names", default=None
)


@contextmanager
def source_names_scope(names: SourceNames) -> Iterator[None]:
    """Use ``names`` for every trace and every lowering of an export."""
    token = _ACTIVE.set(names)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def active_source_names() -> SourceNames | None:
    """Names of the callable that is being exported."""
    return _ACTIVE.get()
