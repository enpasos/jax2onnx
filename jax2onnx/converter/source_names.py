# jax2onnx/converter/source_names.py

"""Find the names that a Python program gives to its arrays and modules.

Tracing replaces the weights of a model by anonymous constants, but it keeps the
array objects. Their names are recovered from the exported callable: the path
from the callable to the array, such as ``layers.0.kernel`` for a Flax NNX model
or ``params.dense.bias`` for a function that reads the variable ``params``. A path
through a global variable or a class attribute starts with its name.

A name leaves out the objects around a model. If two wrappers hold the array at
``model.model.encoder.kernel``, its name is still ``encoder.kernel``. The name of a single
layer stays, as in ``linear.kernel``. Changing state leaves it out, too: this state names
inputs and outputs, and their names must not depend on the number of layers.

The program can hold any object, such as an open file, an endless iterator or the proxy
of a server. The search therefore reads what an object stores, and leaves out what it
would compute.
"""

from __future__ import annotations

from collections import deque
from collections.abc import (
    Callable,
    Collection,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from contextvars import ContextVar
import dis
import functools
import inspect
import sys
from types import CodeType, FunctionType, MethodType, ModuleType
from typing import Any, Final, TypeAlias

import jax
import numpy as np
from jax.tree_util import tree_flatten_with_path

from jax2onnx._compat.jax import Tracer
from jax2onnx.ir_utils import holds_numbers
from jax2onnx.plugins._optional_libraries import is_usable

from .pytree_io import path_name

# An empty name adds nothing to the path. A part without a name has no path.
_Child: TypeAlias = tuple[str | None, object]
_Path: TypeAlias = tuple[str, ...]
_Memory: TypeAlias = tuple[int, tuple[int, ...], tuple[int, ...], str]
_Pending: TypeAlias = tuple[_Path | None, object, bool]
_NumpyArrays: TypeAlias = list[tuple[np.ndarray, _Path]]

# Functions and objects of these packages do not hold the arrays of a model.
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
    type(None),
    np.dtype,
    np.generic,
    ModuleType,
)
_LINEN_COLLECTIONS: Final[frozenset[str]] = frozenset(
    {"params", "batch_stats", "cache", "intermediates"}
)
# A model has far fewer parts; the limits bound the search through large objects
# and through the functions of a large program.
_MAX_OBJECTS: Final[int] = 100_000
_MAX_FUNCTIONS: Final[int] = 2_000
_MAX_ITEMS: Final[int] = 10_000


class _Collection(str):
    """Collection of Flax Linen variables, such as ``params``. It names no module."""


def _memory(array: np.ndarray) -> _Memory:
    """Identify an array by its data: JAX captures a view of a NumPy array."""
    address = array.__array_interface__["data"][0]
    return address, array.shape, array.strides, array.dtype.str


def _converted(array: np.ndarray, like: np.ndarray) -> np.ndarray:
    """Convert ``array`` to the type of ``like``. A number that does not fit is lost."""
    with np.errstate(all="ignore"):
        return array.astype(like.dtype)


def _in_library(owner: object) -> bool:
    """Whether a class or function belongs to a package that needs no search."""
    module = getattr(owner, "__module__", None) or ""
    is_example = module.startswith("jax2onnx.plugins.examples.")
    return module.partition(".")[0] in _LIBRARIES and not is_example


@functools.cache
def _is_installed(module: str) -> bool:
    if module.partition(".")[0] in sys.stdlib_module_names:
        return True
    file = getattr(sys.modules.get(module), "__file__", None) or ""
    return "site-packages" in file or "dist-packages" in file


def _in_program(owner: object) -> bool:
    """Whether a class or function is part of the program, not of a package."""
    module = getattr(owner, "__module__", None) or "__main__"
    return module == "__main__" or not (_in_library(owner) or _is_installed(module))


def _global_reads(code: CodeType) -> Iterator[tuple[str, ...]]:
    """The globals that a function and its inner functions read.

    ``layers.first.weight`` is ``("layers", "first", "weight")``.
    """
    names: tuple[str, ...] = ()
    for instruction in dis.get_instructions(code):
        if instruction.opname == "EXTENDED_ARG":
            continue
        if names and instruction.opname in ("LOAD_ATTR", "LOAD_METHOD"):
            names = (*names, instruction.argval)
            continue
        if names:
            yield names
        is_global = instruction.opname in ("LOAD_GLOBAL", "LOAD_NAME")
        names = (instruction.argval,) if is_global else ()
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            yield from _global_reads(constant)


def _globals(function: FunctionType) -> Iterator[_Child]:
    """The globals that a function reads, and what it reads of a Python module."""
    for names in dict.fromkeys(_global_reads(function.__code__)):
        stored: Mapping[str, object] = function.__globals__
        for name in names:
            if name not in stored:
                break
            part = stored[name]
            if not issubclass(type(part), ModuleType):
                yield name, part
                break
            stored = vars(part)


def _class_attributes(cls: type) -> Iterator[_Child]:
    """The values that a class defines, and its methods, which need no name."""
    for name, stored in list(vars(cls).items()):
        if name.startswith("__") and name != "__call__" and not callable(stored):
            continue  # For example the annotations, which can fail to evaluate.
        # Another descriptor, such as a class property, can compute its value.
        part = getattr(cls, name) if _in_library(type(stored)) else stored
        if isinstance(part, property):
            part = part.fget
        yield ("" if hasattr(type(part), "__get__") else name), part


def _shared(value: object) -> Iterator[_Child]:
    """Values that a function or class uses and that no object of the model holds."""
    if isinstance(value, FunctionType) and _in_program(value):
        yield from _globals(value)
    elif isinstance(value, type) and _in_program(value):
        yield from _class_attributes(value)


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


def _bound_arguments(call: functools.partial[Any]) -> Iterator[_Child]:
    try:
        parameters = list(inspect.signature(call.func).parameters)
    except (TypeError, ValueError):
        parameters = []
    for index, value in enumerate(call.args):
        yield (parameters[index] if index < len(parameters) else str(index)), value
    yield from call.keywords.items()


def _items(value: object) -> Iterator[_Child]:
    """The entries of a dictionary, a list or a similar container.

    The methods of a subclass are not used.
    """
    kinds: tuple[Any, ...] = (list, tuple, dict, deque)
    for kind in kinds:
        if isinstance(value, kind) and kind.__len__(value) <= _MAX_ITEMS:
            is_dictionary = kind is dict
            pairs = (
                kind.items(value) if is_dictionary else enumerate(kind.__iter__(value))
            )
            yield from ((str(key), part) for key, part in pairs)


def _keys(value: object) -> frozenset[object]:
    """The keys of a dictionary of Python or Flax."""
    if isinstance(value, dict):
        return frozenset(dict.keys(value))
    if isinstance(value, Mapping) and _in_library(type(value)):
        return frozenset(value)
    return frozenset()


def _attributes(value: object) -> Iterator[tuple[str, object]]:
    """The attributes that an object stores; no property of it is evaluated."""
    yield from ((str(name), part) for name, part in _stored(value).items())
    for cls in type(value).__mro__:
        slots = vars(cls).get("__slots__", ())
        for name in (slots,) if isinstance(slots, str) else slots:
            if not name.startswith("__") and hasattr(value, name):
                yield name, getattr(value, name)


def _stored(value: object) -> Mapping[str, object]:
    try:
        return vars(value)
    except TypeError:
        return {}


def wrapped_function(value: object) -> object:
    """The function inside of, for example, the result of jax.vmap or jax.jit.

    ``__getattr__`` is not asked: a Flax Linen module would run ``setup``.
    """
    if not callable(value):
        return None
    if inspect.getattr_static(value, "__wrapped__", None) is None:
        return None
    try:
        return getattr(value, "__wrapped__", None)
    except Exception:  # A property can raise any error.
        return None


@functools.cache
def _flax_types() -> tuple[tuple[type, ...], tuple[type, ...], tuple[type[Any], ...]]:
    """Flax NNX variables, Flax NNX modules and Flax Linen modules."""
    if not is_usable("flax"):
        return (), (), ()
    from flax import linen, nnx

    return (nnx.Variable,), (nnx.Pytree,), (linen.Module,)


@functools.cache
def _model_types() -> tuple[tuple[type, ...], tuple[type, ...]]:
    """The types with state that a call can change, and those of random streams."""
    if not is_usable("flax"):
        return (), ()
    from flax import linen, nnx

    return (nnx.Pytree, nnx.State, linen.Module), (nnx.Rngs, nnx.RngStream)


def _is_model(value: object) -> bool:
    """Whether ``value`` is a model, not only a random stream that a program uses."""
    models, streams = _model_types()
    return issubclass(type(value), models) and not issubclass(type(value), streams)


def _children(value: object) -> Iterator[_Child]:
    """The parts that ``value`` holds."""
    if type(value) in (list, tuple, dict):
        yield from _items(value)
        return
    if isinstance(value, functools.partial):
        yield "", value.func
        yield from _bound_arguments(value)
        return
    if isinstance(value, MethodType):
        yield "", value.__self__
        yield "", value.__func__
        return
    if isinstance(value, type):
        if _in_program(value):
            yield from (("", base) for base in value.__bases__)
        return
    wrapped = wrapped_function(value)
    if callable(wrapped):
        yield "", wrapped
    variables, nnx_module, linen_module = _flax_types()
    if isinstance(value, FunctionType):
        if not _in_library(value):
            yield from _function_children(value)
        elif wrapped is None:
            # For example nnx.capture(model), which does not tell what it wraps.
            for _, part in _function_children(value):
                is_function = isinstance(part, (FunctionType, MethodType))
                if isinstance(part, (*nnx_module, *linen_module)) or (
                    is_function and not _in_library(part)
                ):
                    yield "", part
        return
    if isinstance(value, linen_module) and value.scope is not None:
        # The module was bound to its variables.
        yield from ((_Collection(name), part) for name, part in value.variables.items())
    try:
        entries = tree_flatten_with_path(value, is_leaf=lambda part: part is not value)
    except (TypeError, ValueError):  # For example keys that cannot be sorted.
        entries = ([], None)
    for path, part in entries[0]:
        if not path:
            continue
        name = "" if isinstance(value, variables) else path_name(path)
        # Private fields of a wrapper are for example those of eqx.filter_jit(model).
        is_private = callable(wrapped) and name.startswith("_")
        yield None if is_private else name, part
    if isinstance(value, variables):
        return
    yield from _items(value)
    # The parts of a pytree do not include its static attributes.
    searched = not _in_library(type(value))
    if searched or callable(value) or isinstance(value, nnx_module):
        named = _in_program(type(value))
        for name, part in _attributes(value):
            if named or not name.startswith("_"):
                yield name, part
            elif searched:  # The internal names of a package tell nothing.
                yield None, part
    if searched:
        yield "", type(value)


def _named_children(value: object) -> Iterator[_Child]:
    """The parts that ``value`` holds; collections of Flax Linen are marked."""
    keys = _keys(value)
    in_collections = "params" in keys and keys <= _LINEN_COLLECTIONS
    for name, part in _children(value):
        yield (_Collection(name) if in_collections and name else name), part


def _searched(children: Iterator[_Child]) -> Iterator[_Child]:
    """The children that can hold arrays.

    Any object of the program can appear here. One that raises an error when it is
    inspected, such as a configuration that rejects unknown names, is left out.
    """
    while True:
        try:
            name, part = next(children)
            searched = not isinstance(part, _LEAF_TYPES)
        except StopIteration:
            return
        except Exception:
            continue
        if searched:
            yield name, part


def _joined(path: _Path | None, name: str | None) -> _Path | None:
    if path is None or name is None:
        return None
    return (*path, name) if name else path


def _is_weight(value: object, holder: object) -> bool:
    """Whether ``value`` is an array of an object, not a variable of a function.

    A single number, such as the counter of a random stream, does not tell where the
    model is.
    """
    if isinstance(value, np.ndarray) and not holds_numbers(value):
        return False
    return (
        isinstance(value, (np.ndarray, jax.Array))
        and value.ndim > 0
        and not isinstance(holder, (FunctionType, functools.partial))
    )


def _names(path: _Path) -> _Path:
    return tuple(part for part in path if not isinstance(part, _Collection))


def _path_name(path: _Path) -> str | None:
    return ".".join(_names(path)) or None


def _path_to_model(layers: Collection[_Path]) -> _Path:
    """Path of the innermost object that contains all ``layers``.

    A single layer keeps its name. So does a list, because numbers name nothing. A
    layer that has only the name of a collection is a whole Flax Linen model.
    """
    layers = {(*_names(layer[:-1]), *layer[-1:]) for layer in layers}
    model: _Path = ()
    while len(parts := {layer[: len(model) + 1] for layer in layers}) == 1:
        (inner,) = parts
        deeper = {layer[len(inner)] for layer in layers if len(layer) > len(inner)}
        if inner == model or not deeper or any(map(str.isdecimal, deeper)):
            break
        model = inner
    return model


def _is_inside(path: _Path, holder: _Path) -> bool:
    return path[: len(holder)] == holder


def _path_to_state(layers: Collection[_Path], modules: Collection[_Path]) -> _Path:
    """Path of the object in which the names of changing state start.

    This is the model, also if it has a single layer. If the callable uses several
    models, it is the innermost object that contains them.
    """
    places = {*modules}
    models = {
        path
        for path in places
        if not any(path[:length] in places for length in range(len(path)))
    }
    if len(models) != 1:
        return _path_to_model(models or layers)
    (model,) = models
    inner = _path_to_model([layer for layer in layers if _is_inside(layer, model)])
    return max(model, inner, key=len)


def _without(path: _Path, holder: _Path) -> _Path:
    """Leave out what ``path`` has in common with the path of ``holder``."""
    for part in holder:
        if path[:1] != (part,):
            break
        path = path[1:]
    return path


class SourceNames:
    """Paths from an exported callable to its arrays and modules."""

    def __init__(self, function: Callable[..., Any]) -> None:
        self._function = function
        # The first path is the shortest one, because the search goes level by level.
        self._paths: dict[int, _Path | None] = {id(function): ()}
        self._memory: dict[_Memory, _Path] = {}
        self._numpy_arrays: dict[tuple[int, ...], _NumpyArrays] = {}
        # The arrays of a shape by their first entries, after a conversion to a type.
        self._similar: dict[tuple[Any, ...], dict[bytes, _NumpyArrays]] = {}
        self._alive: list[object] = [function]
        self._created: list[object] = []
        # The objects with weights, and the modules: those of the callable, and those
        # that it shares with other code, for example through a global variable.
        layers: tuple[set[_Path], set[_Path]] = (set(), set())
        modules: tuple[set[_Path], set[_Path]] = (set(), set())
        pending: deque[_Pending] = deque([((), function, False)])
        functions = 0
        while pending and len(self._alive) < _MAX_OBJECTS:
            path, value, is_shared = pending.popleft()
            if path is not None and _is_model(value):
                modules[is_shared].add(path)
            functions += isinstance(value, FunctionType)
            if isinstance(value, FunctionType) and functions > _MAX_FUNCTIONS:
                continue
            for name, part in _searched(_named_children(value)):
                place = _joined(path, name)
                if place and _is_weight(part, value):
                    layers[is_shared].add(place[:-1])
                self._add(place, part, pending, is_shared)
            for name, part in _searched(_shared(value)):
                self._add(_joined((), name), part, pending, True)
        own, shared = layers
        self._model = _path_to_model(own or shared)
        self._state = _path_to_state(own or shared, modules[0] or modules[1])

    def _add(
        self,
        path: _Path | None,
        part: object,
        pending: deque[_Pending],
        is_shared: bool,
    ) -> None:
        known = id(part) in self._paths
        if known and (path is None or self._paths[id(part)] is not None):
            return
        self._paths[id(part)] = path
        if not known:
            self._alive.append(part)
        if isinstance(part, np.ndarray):
            if path and holds_numbers(part):
                self._memory.setdefault(_memory(part), path)
                self._numpy_arrays.setdefault(part.shape, []).append((part, path))
        elif not isinstance(part, jax.Array):
            pending.append((path, part, is_shared))

    @property
    def model(self) -> _Path:
        """Path of the innermost object that contains all layers."""
        return self._model

    @property
    def objects(self) -> Sequence[object]:
        """The callable and the modules, variables and arrays that it holds."""
        return self._alive

    def search_again(self) -> None:
        """Also know the arrays that the objects have received since the search."""
        later = SourceNames(self._function)
        self._paths = {**later._paths, **self._paths}
        self._memory = {**later._memory, **self._memory}
        self._numpy_arrays, self._similar = later._numpy_arrays, {}
        self._created += later._alive  # Their identities must stay unique.
        self._model = self._model or later._model
        self._state = self._state or later._state

    @contextmanager
    def including(self, copy: Callable[..., Any]) -> Iterator[None]:
        """Also know the objects of ``copy``, the callable with other arrays."""
        paths = self._paths
        names = SourceNames(copy)
        self._paths = paths | names._paths
        try:
            yield
        finally:
            self._paths = paths

    def path(self, value: object) -> str | None:
        """Path of an array or module object; None if the callable does not hold it."""
        return _path_name(self.place(value) or ())

    def name(self, value: object) -> str | None:
        """Path of an array or module object inside the model.

        It is None for the model itself and for an object around it.
        """
        return _path_name(self.path_in_model(self.place(value) or ()))

    def path_in_model(self, path: _Path) -> _Path:
        """Leave out the objects around the model from a path."""
        return _without(_names(path), self._model)

    def state_name(self, path: _Path) -> str:
        """Name of the state at ``path`` for the inputs and outputs of the model."""
        path = _names(path)
        inside = _without(path, self._state)
        if inside and inside[0].isdecimal():  # A number names nothing.
            inside = path[-len(inside) - 1 :]
        return ".".join(inside)

    def place(self, value: object) -> _Path | None:
        """The parts of the path: ``()`` is the callable itself, None is not in it."""
        path = self._paths.get(id(value))
        if path is None and isinstance(value, np.ndarray):
            path = self._memory.get(_memory(value))
        if path is None and isinstance(value, (np.ndarray, jax.Array)):
            path = self._converted_path(value)
        return path

    def _converted_path(self, value: np.ndarray | jax.Array) -> _Path | None:
        """Path of the only NumPy array that JAX can have converted to ``value``.

        Without x64, JAX turns a captured float64 array into a new float32 one,
        and JAX before 0.9 copies every NumPy array.
        """
        if isinstance(value, Tracer) or value.shape not in self._numpy_arrays:
            return None
        array = np.asarray(value)
        if array.size < 2 or (array == array.flat[0]).all():
            return None  # Such an array can just as well come from somewhere else.
        matches = {
            path
            for original, path in self._with_first_entries(array)
            if np.array_equal(_converted(original, array), array)
        }
        return matches.pop() if len(matches) == 1 else None

    def _with_first_entries(self, array: np.ndarray) -> _NumpyArrays:
        """The NumPy arrays that begin like ``array`` after a conversion to its type."""
        kind = array.shape, array.dtype
        if kind not in self._similar:
            similar = self._similar[kind] = {}
            for original, path in self._numpy_arrays[array.shape]:
                if np.iscomplexobj(original) and not np.iscomplexobj(array):
                    continue
                first = _converted(original.flat[:16], array).tobytes()
                similar.setdefault(first, []).append((original, path))
        return self._similar[kind].get(array.flat[:16].tobytes(), [])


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
