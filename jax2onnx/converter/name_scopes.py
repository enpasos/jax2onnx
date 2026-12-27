# jax2onnx/converter/name_scopes.py

"""Name the nodes and values of an equation after its place in the JAX program."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
import functools
import itertools
import os
import re
from types import FunctionType
from typing import (
    Any,
    ContextManager,
    Final,
    Protocol,
    TypeAlias,
    runtime_checkable,
)

import jax

from jax2onnx._compat.jax import (
    Jaxpr,
    JaxprEqn,
    bodies,
    called_function,
    named_scopes,
)
from jax2onnx.plugins._optional_libraries import is_usable

from .source_names import SourceNames, active_source_names, wrapped_function

_Path: TypeAlias = tuple[str, ...]

# In a scope of module_call_scopes, this character separates the path of the module
# from the scope that an inner Flax Linen module enters. No other scope contains it.
_SEPARATOR: Final[str] = "\x1f"
# Ends the scope of a function that is called, for example under ``jax.jit``.
_CALL: Final[str] = "()"
# Begins the scope of a copy. Transformations such as ``nnx.remat`` call a copy of a
# module, which the exported callable does not hold. The arrays that it reads tell
# later which module it is a copy of.
_COPY: Final[str] = "\x1e"
_COPY_NUMBERS: Final[Iterator[int]] = itertools.count()
# Begins the scope of a body that Flax Linen transformed, for example with ``nn.jit``.
# Equal modules share the body, which enters the scope of the first one. The arrays
# tell here, too, which module it is.
_SHARED: Final[str] = "\x1d"
# Follows the scope of a Flax Linen module that has the name of the module around it.
# Without it, the same name again is a call of the module's own method.
_PART: Final[str] = "\x1c"
# Follows the scope of an ``nn.Sequential`` whose layers belong to other modules. This
# scope adds nothing to the names.
_CONTAINER: Final[str] = "\x1a"
# Flax Linen gives such a name to a sequence without one, also after ``nn.jit``.
_UNNAMED_SEQUENCE: Final[re.Pattern[str]] = re.compile(r"\w*Sequential_\d+")
# Stands for the model, or a part of it that contains all layers. Neither adds
# anything to the names.
_MODEL: Final[str] = "\x1b"


@dataclass(frozen=True)
class _Running:
    """The module whose call is being traced."""

    path: str = ""
    copy: SourceNames | None = None  # Names of the parts, if it is part of a copy.
    linen: _Path = ()  # Path and scope of the innermost Linen module.


_RUNNING: ContextVar[_Running] = ContextVar(
    "jax2onnx_running_module", default=_Running()
)


def _relative(path: str, enclosing: str) -> str:
    if path == enclosing:
        return ""
    return path.removeprefix(f"{enclosing}.") if enclosing else path


def bound_method(stored: Any, instance: object) -> Any:
    """The method of ``instance`` for what its class stores: a function, a static
    method or any other object that can be called."""
    bind = getattr(type(stored), "__get__", None)
    return stored if bind is None else bind(stored, instance, type(instance))


def _wraps_function(module: object) -> bool:
    """Tell ``eqx.filter_jit(function)`` from ``eqx.filter_jit(model)``."""
    wrapped = wrapped_function(module)
    if wrapped is None or isinstance(wrapped, FunctionType):
        return wrapped is not None
    return _wraps_function(wrapped)


def _called(module: Any, names: SourceNames, caller: _Running) -> _Running:
    if names.place(module) is not None:
        return _Running(names.name(module) or caller.path)
    copy = caller.copy
    if copy is None or copy.place(module) is None:
        return _Running(copy=SourceNames(module))
    return _Running(copy.name(module) or caller.path, copy)


@contextmanager
def module_call_scope(module: Any) -> Iterator[None]:
    """Trace a call of ``module`` in the scope of its path.

    Nothing changes if it has this scope already, or enters one itself.
    """
    names = active_source_names()
    if (
        names is None
        or not isinstance(module, _module_types())
        or _wraps_function(module)
    ):
        yield
        return
    caller = _RUNNING.get()
    called = _called(module, names, caller)
    if called.copy in (None, caller.copy):
        place = _relative(called.path, caller.path)
    else:
        place = f"{_COPY}{next(_COPY_NUMBERS)}"
    scope = place + _SEPARATOR + _inner_scope(module)
    with (
        _running(called),
        nullcontext() if scope == _SEPARATOR else jax.named_scope(scope),
    ):
        yield


def _scoped_call(original: Any) -> Callable[..., Any]:
    @functools.wraps(original)
    def call(self: Any, /, *args: Any, **kwargs: Any) -> Any:
        with module_call_scope(self):
            return bound_method(original, self)(*args, **kwargs)

    return call


def linen_scope(module: Any) -> str | None:
    """The scope that a Flax Linen module enters when it is called."""
    if not is_usable("flax"):
        return None
    from flax import linen

    if not isinstance(module, linen.Module):
        return None
    # A transformation such as nn.jit derives a class. It calls the original one.
    derived = linen.transforms.__name__
    kinds = (kind for kind in type(module).__mro__ if kind.__module__ != derived)
    return module.name or next(kinds).__name__


def _is_container(module: Any) -> bool:
    """Whether a Flax Linen module only calls layers that belong to other modules.

    So does the sequence in a module with ``nn.Sequential([nn.Dense(4), nn.relu])(x)``.
    """
    from flax import linen

    return (
        type(module) is linen.Sequential
        and module.scope is not None
        and _UNNAMED_SEQUENCE.fullmatch(module.name or "") is not None
        and not jax.tree.leaves(module.variables)
    )


def linen_scopes(module: Any) -> tuple[str, ...]:
    """The scopes for a call of ``module``, if it is a Flax Linen module."""
    scope = linen_scope(module)
    if scope is None:
        return ()
    if _is_container(module):
        return (scope, _CONTAINER)
    caller, called = _RUNNING.get().linen, (*_linen_path(module), scope)
    is_part = called != caller and called[-1:] == caller[-1:]
    return (scope, _PART) if is_part else (scope,)


@contextmanager
def _linen_call(module: Any, scopes: tuple[str, ...]) -> Iterator[None]:
    running = _RUNNING.get()
    if not _is_container(module):
        called = (*_linen_path(module), linen_scope(module) or "")
        running = replace(running, linen=called)
    with ExitStack() as contexts:
        contexts.enter_context(_running(running))
        for scope in scopes:
            contexts.enter_context(jax.named_scope(scope))
        yield


def linen_call_scope(module: Any) -> ContextManager[None]:
    """Trace a call of a Flax Linen layer that a plugin replaced, as Flax does."""
    return _linen_call(module, linen_scopes(module))


def _call_linen(
    method: Callable[..., Any], args: Any, kwargs: Any, context: Any
) -> Any:
    """Continue a call of a Flax Linen module. Flax has entered its scope."""
    with _linen_call(context.module, linen_scopes(context.module)[1:]):
        return method(*args, **kwargs)


def _inner_scope(module: Any) -> str:
    """The scope of the Flax Linen module that a Flax NNX module wraps, if it does."""
    scopes = [scope for part in vars(module).values() if (scope := linen_scope(part))]
    return scopes[0] if len(scopes) == 1 else ""


def program_scopes(names: SourceNames, program: Jaxpr) -> _Path:
    """The scopes that would be a part of every name in the exported model.

    Flax Linen names a model after its class. The parts that contain all layers
    follow, maybe after the names of the variables that hold the parameters. A
    program can also consist only of calls of one function under ``jax.jit``.
    """
    models: dict[_Path, str] = {}
    for value in names.objects:
        if (scope := linen_scope(value)) is None:
            continue
        place = names.place(value)
        # The parts of a model come after the model.
        if place is not None and not any(
            place[: len(model)] == model for model in models
        ):
            models[place] = scope
    if len(models) == 1:
        return (*models.values(), *names.model)
    outermost = {next(iter(_scopes(eqn)), "") for eqn in program.eqns}
    scope = outermost.pop() if len(outermost) == 1 else ""
    return (scope,) if scope.endswith(_CALL) else ()


def _linen_path(module: Any) -> _Path:
    """Path that Flax gives to a running Linen module; ``()`` is the model."""
    if linen_scope(module) is None or module.scope is None:
        return ()
    return tuple(module.path)


def module_path(module: Any) -> str | None:
    """Path of a running module inside the model, such as ``encoder.layers_0``.

    It is None for the model itself, for an object around it and for all others.
    """
    names = active_source_names()
    if names is None:
        return None
    # The variables of a Linen module have the path that Flax gives to it. The model
    # can be a part of other objects, for example of a dictionary.
    path, model = _linen_path(module), names.model
    for start in range(len(model)):
        levels = model[start:]
        if path[: len(levels)] == levels[: len(path)]:
            path = path[len(levels) :]
            break
    return ".".join(path) or names.name(module)


@functools.cache
def _module_types() -> tuple[type, ...]:
    """Modules that do not enter a scope with their own name when called."""
    types: list[type] = []
    if is_usable("flax"):
        from flax import nnx

        types.append(nnx.Pytree)
    if is_usable("equinox"):
        import equinox

        types.append(equinox.Module)
    return tuple(types)


@contextmanager
def _running(module: _Running) -> Iterator[None]:
    token = _RUNNING.set(module)
    try:
        yield
    finally:
        _RUNNING.reset(token)


def inside_module(path: str | None) -> ContextManager[None]:
    """Name the modules that are called inside relative to the one at ``path``.

    ``None`` is the module that is already running.
    """
    running = replace(_RUNNING.get(), linen=())
    return _running(running if path is None else replace(running, path=path))


@contextmanager
def module_call_scopes() -> Iterator[None]:
    """Trace each call of a module in a ``jax.named_scope`` with the module's path.

    Flax Linen modules do this themselves. Flax NNX and Equinox modules do not
    know their names; the exported callable that holds them does.
    """
    names = active_source_names()
    if names is None:
        yield
        return
    owners = {
        owner: None
        for kind in {type(value) for value in names.objects}
        if issubclass(kind, _module_types())
        for owner in kind.__mro__
        if "__call__" in vars(owner)
    }
    originals = [(owner, vars(owner)["__call__"]) for owner in owners]
    try:
        for owner, original in originals:
            setattr(owner, "__call__", _scoped_call(original))
        with ExitStack() as contexts:
            if is_usable("flax"):
                from flax import linen

                # A program can turn off the scopes that Flax Linen modules enter.
                contexts.enter_context(linen.override_named_call(True))
                contexts.enter_context(linen.intercept_methods(_call_linen))
            yield
    finally:
        for owner, original in originals:
            setattr(owner, "__call__", original)


def _scopes(eqn: JaxprEqn) -> tuple[str, ...]:
    """The scopes of what ``eqn`` creates, from the outermost to the innermost."""
    return (*named_scopes(eqn), *body_scopes(eqn, id(eqn)))


def _without_marks(scopes: Iterable[str]) -> Iterator[tuple[str, bool]]:
    """The ``scopes`` that can add to a name, each with whether ``_PART`` follows."""
    for scope, following in itertools.pairwise((*scopes, "")):
        if scope not in (_PART, _CONTAINER) and following != _CONTAINER:
            yield scope, following == _PART


def body_scopes(eqn: JaxprEqn, number: int | None = None) -> tuple[str, ...]:
    """The scope that ``eqn`` adds around its body, for example that of a function.

    ``number`` tells the shared bodies in a program from each other.
    """
    if not (module := _module_of_body(eqn)):
        return called_function(eqn)
    number = next(_COPY_NUMBERS) if number is None else number
    around = [scope for scope, _ in _without_marks(named_scopes(eqn))]
    caller = "".join(around[-1:]).partition(".")[0]
    return (_SEPARATOR.join((f"{_SHARED}{number}", caller, module)),)


def _module_of_body(eqn: JaxprEqn) -> str:
    """The Flax Linen module that the body of ``eqn`` was traced for.

    The name of the method can follow, as in ``encoder.attend``.
    """
    for scopes, inner in itertools.islice(_with_body(eqn), 1, None):
        call = inner.params.get("call")
        if isinstance(call, _FunctionCall):
            scopes = (*scopes, *call.scopes, "")
        if scopes:
            return scopes[0] if _is_transformed_by_linen(eqn) else ""
    return ""


def _is_transformed_by_linen(eqn: JaxprEqn) -> bool:
    """Whether Flax Linen called JAX, as it does for ``nn.jit`` and ``nn.remat``."""
    if not is_usable("flax"):
        return False
    from flax.core import lift

    frames = getattr(eqn.source_info.traceback, "frames", None) or ()
    library = os.path.join(os.path.dirname(jax.__file__), "")
    files: Iterator[str] = (frame.file_name for frame in frames)
    caller = next((file for file in files if not file.startswith(library)), None)
    return bool(caller == lift.__file__)


def captured_arrays(eqn: JaxprEqn) -> Iterator[Any]:
    """The arrays that the body of ``eqn`` contains as constants."""
    for body, arrays in bodies(eqn):
        yield from arrays
        for inner in body.eqns:
            yield from captured_arrays(inner)


@runtime_checkable
class _FunctionCall(Protocol):
    """The call of an ONNX function, as a parameter of an equation."""

    @property
    def scopes(self) -> tuple[str, ...]: ...

    @property
    def module_path(self) -> str | None: ...

    @property
    def weights(self) -> dict[int, str]: ...


def _with_body(
    eqn: JaxprEqn, scopes: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], JaxprEqn]]:
    """``eqn`` and the equations in its body, each with the scopes around it there."""
    yield scopes, eqn
    for body, _ in bodies(eqn):
        for inner in body.eqns:
            yield from _with_body(inner, (*scopes, *named_scopes(inner)))


def _path_of(scopes: Iterable[str], *parts: str) -> _Path:
    """The path that the names of ``scopes``, without functions, and ``parts`` form."""
    modules = (scope for scope in scopes if not scope.endswith(_CALL))
    names = (*NameScope().inside(modules).parts, *parts)
    return tuple(part for name in names for part in name.split(".") if part)


def _modules_inside(eqn: JaxprEqn) -> tuple[set[_Path], set[str]]:
    """The paths of the modules that the body of ``eqn`` names in its scopes.

    The second set contains those that are ONNX functions.
    """
    scopes_inside: set[tuple[str, ...]] = set()
    named: set[_Path] = set()
    functions: set[str] = set()
    for scopes, inner in _with_body(eqn):
        scopes_inside.add(scopes)
        call = inner.params.get("call")
        if isinstance(call, _FunctionCall):
            path = "" if call.scopes else call.module_path or ""
            functions.update([path] if path else [])
            around = () if path else (*scopes, *call.scopes)
            for weight in ("", *call.weights.values()):
                named.add(_path_of(around, path, weight.rpartition(".")[0]))
    return named | set(map(_path_of, scopes_inside)), functions


def _outside(module: str, inner: _Path) -> str:
    """The part of a module's path that ``inner`` does not repeat.

    ``layers.0.linear`` is ``layers.0`` outside of ``linear``. Other scopes can lie
    between those of the modules.
    """
    parts = module.split(".")
    for part in reversed(inner):
        if parts[-1:] == [part]:
            parts.pop()
    return ".".join(parts)


def _common_module(modules: Iterable[str]) -> str:
    """The innermost module that contains all ``modules``, such as ``layers.0``."""
    paths = [module.split(".") for module in modules]
    if not paths:
        return ""
    common: list[str] = []
    for parts in zip(*paths):
        if len(set(parts)) != 1:
            break
        common.append(parts[0])
    end = len(common)
    if any(len(path) > end and path[end].isdecimal() for path in paths):
        common = common[:-1]  # Not ``layers``, because each ``layers.0`` is a module.
    return ".".join(common)


def _place(candidates: Sequence[set[str]]) -> str:
    """The module that the arrays of an equation lead to.

    Each module with such arrays has a set of ``candidates``: with ``encoder.linear``,
    the scope ``linear`` can be a part of ``encoder``.
    """
    if candidates and (common := set.intersection(*candidates)):
        return min(common, key=len)
    return _common_module(min(places, key=len) for places in candidates)


@dataclass(frozen=True)
class NameScope:
    """The named scopes around an equation, from the outermost to the innermost.

    They come from ``jax.named_scope``, from the calls of modules, and from the
    module that holds the arrays which the equation reads. The last one covers
    functions with parameter dictionaries. A function under ``jax.jit`` that reads
    no such array adds its own name.
    """

    parts: tuple[str, ...] = ()
    # The name of the innermost Flax Linen module, _MODEL if it adds nothing, or _CALL
    # if the innermost scope is a function.
    own: str = ""
    # The parts up to this module. The method that runs can follow in ``parts``.
    module: tuple[str, ...] = ()
    # Paths of the modules that the scopes of copies stand for. The functions that
    # read weights are here, too: the places of the weights replace their names.
    places: Mapping[str, str] = field(default_factory=dict)
    # The scope that the innermost Linen module enters, and its name. They differ in a
    # body that equal modules share. If ``own`` has another value, the module follows.
    linen: tuple[str, str] | None = None
    # Scopes that add nothing to the names: see ``program_scopes``. The first ``level``
    # ones are around this scope.
    model: _Path = ()
    level: int = 0

    def enter(self, eqn: JaxprEqn, array_paths: Iterable[str]) -> NameScope:
        """Return the scope of ``eqn``, which reads the arrays at ``array_paths``."""
        named, functions = _modules_inside(eqn)
        modules = {path.rpartition(".")[0] for path in array_paths} | functions
        scope = self.inside(_scopes(eqn))
        if scope.linen and not scope.own:
            first, real = scope.linen
            named = {(real, *x[1:]) if x[:1] == (first,) else x for x in named}
        candidates = [{_outside(module, x) for x in named} for module in modules]
        return scope.at(_place(candidates))

    def inside(self, scopes: Iterable[str]) -> NameScope:
        """Return the last one of ``scopes``, which follow each other inside this one."""
        scope = self
        for name, is_part in _without_marks(scopes):
            scope = scope._inside(name, is_part)
        return scope

    def _enter(self, name: str, own: str) -> NameScope:
        parts = (*self.parts, name) if name else self.parts
        return replace(self, parts=parts, own=own, module=parts)

    def _level(self, scope: str) -> int | None:
        """The place of ``scope`` in ``model``, if it follows there or is the first."""
        places = (*range(self.level, len(self.model)), 0)
        return next((x for x in places if self.model[x : x + 1] == (scope,)), None)

    def _enter_linen(self, scope: str, name: str) -> NameScope:
        """Return the scope of the Linen module ``name``, which enters ``scope``."""
        entered = replace(self, linen=(scope, name))
        if name != _MODEL:
            return entered._enter(name, name)
        level = self._level(scope)
        level = self.level if level is None else level
        return replace(entered._enter("", _MODEL), level=level + 1)

    def _inside(self, name: str, is_part: bool) -> NameScope:
        # Equinox enters a scope with the type of a layer, which names no layer.
        if not name or name.startswith("eqx."):
            return self
        path, is_module, inner = name.partition(_SEPARATOR)
        if path.startswith(_COPY):
            return self.at(self.places.get(path, ""))._enter("", inner)
        if path.startswith(_SHARED):
            caller, _, first = inner.partition(_SEPARATOR)
            return self._shared(self.places.get(path), caller, first)
        if is_module:
            return self._enter(path, inner)
        # The private helpers of a function or module add nothing to its name.
        if name.endswith(_CALL):
            is_helper = name.startswith("_") and self.own == _CALL
            if is_helper or name in self.model or name in self.places:
                return self._enter("", _CALL)
            return self._enter(name.removesuffix(_CALL).strip("_"), _CALL)
        # A Linen module ``encoder`` enters ``encoder.attend`` for its method. If the
        # method calls the module itself, ``encoder`` follows once more.
        module, _, method = name.partition(".")
        first, real = self.linen or (self.own, self.own)
        if module == first and real != self.own:
            scope = self._enter_linen(module, real)
        elif module == first and not is_part:
            scope = self
        else:
            level = self._level(module)
            # The model can call its own method inside of another scope.
            is_own = bool(method) and not is_part
            is_model = level is not None and (level >= self.level or is_own)
            scope = self._enter_linen(module, _MODEL if is_model else module)
        if not method:
            return replace(scope, parts=scope.module)
        if method.startswith(("_", "<lambda>")):
            return scope
        if scope.parts == self.parts:
            return replace(scope, parts=(*scope.parts, method))
        return replace(scope, parts=(*self.parts, f"{scope.own}.{method}"))

    def _shared(self, place: str | None, caller: str, first: str) -> NameScope:
        """Return the scope for a body whose first scope is ``first``.

        The body was traced for this module or method. The module at ``place`` uses it
        here. This is None if the body reads no arrays.
        """
        first, _, method = first.partition(".")
        around, _, name = (place or "").rpartition(".")
        if place and self.at(place) is not self:
            return replace(self.at(around), own="", linen=(first, name))
        # The model has no module around it. A module that contains all layers has
        # the same place as the model.
        is_model = bool(self.model) and not (place or self.own or self.linen)
        if is_model or (place == "" and not method and first != caller):
            return replace(self, own="", linen=(first, _MODEL))
        is_own = first == caller
        if place is not None:
            # The arrays belong to this module, so it calls its own method.
            is_own |= self.own == (name or (_MODEL if method else ""))
        return replace(self, linen=(first, self.own)) if is_own else self

    def _has_part(self, module: str) -> bool:
        """Whether ``module`` is a part of this module and has the same name."""
        rest = module
        for part in self.module:
            inner = _relative(rest, part)
            # A Linen module ``encoder`` can have the scope ``encoder.attend``.
            rest = inner if inner != rest else _relative(rest, part.partition(".")[0])
        return rest == self.own and rest not in ("", module)

    def at(self, module: str) -> NameScope:
        """Return the scope of a module or function, which this one may contain."""
        if self._has_part(module):
            return self._enter(self.own, self.own)
        rest = module
        for part in self.parts:
            if f"{part}.".startswith(f"{rest}."):
                return self  # The module is around this scope.
            rest = _relative(rest, part)
        name = rest.rpartition(".")[2]
        # The path of a Linen variable can start with the name of a dictionary.
        if name in ("", self.own):
            return self
        return self._enter(rest, name)

    def call(self, path: str) -> NameScope:
        """Return the scope for a call of the module or function at ``path``."""
        for scopes in (self.parts, self.module):
            rest = path
            for end, part in enumerate(scopes, 1):
                if rest == part:
                    # What follows comes from arrays, which are parts of the module.
                    return replace(self, parts=scopes[:end])
                rest = _relative(rest, part)
        return self.at(path)

    def with_places(
        self,
        equations: Iterable[JaxprEqn],
        array_paths: Callable[[JaxprEqn], Iterable[str]],
    ) -> NameScope:
        """Find out what the scopes of copies and functions in ``equations`` stand for.

        ``array_paths`` returns the paths of the arrays that an equation reads. If a
        copy reads ``encoder.linear.kernel`` in the scope of its part ``linear``, it
        is a copy of ``encoder``.
        """
        by_part: dict[str, list[set[str]]] = {}
        direct: dict[str, list[set[str]]] = {}
        for eqn in equations:
            scopes = _scopes(eqn)
            if not any(
                name.startswith((_COPY, _SHARED)) or name.endswith(_CALL)
                for name in scopes
            ):
                continue
            named, functions = _modules_inside(eqn)
            modules = {path.rpartition(".")[0] for path in array_paths(eqn)} | functions
            for index, name in enumerate(scopes, 1):
                if name.endswith(_CALL) and any(modules):
                    by_part[name] = [{""}]
                if not name.startswith((_COPY, _SHARED)):
                    continue
                copy, _, first = name.partition(_SEPARATOR)
                first = first.rpartition(_SEPARATOR)[2].partition(".")[0]
                part = _path_of(scopes[index:])
                inner = {(*part, *path) for path in named}
                if copy.startswith(_SHARED):
                    inner = {x[1:] if x[:1] == (first,) else x for x in inner}
                for module in modules:
                    outer = {_outside(module, path) for path in inner}
                    places = direct if outer == {module} else by_part
                    places.setdefault(copy, []).append(outer)
        found = {name: _place(x) for name, x in (direct | by_part).items()}
        return replace(self, places={**self.places, **found})

    def path_of_copy(self, eqn: JaxprEqn) -> str | None:
        """Path of the innermost copy of a module, or part of one, around ``eqn``."""
        inner: list[str] = []
        for scope in reversed(named_scopes(eqn)):
            if scope.startswith(_COPY):
                place = self.places.get(scope.partition(_SEPARATOR)[0], "")
                return ".".join((place, *_path_of(inner))).strip(".") or None
            inner.insert(0, scope)
        return None

    def function(self) -> NameScope:
        """Return the scope for the body of an ONNX function that is called here."""
        return NameScope(model=self.model[self.level :])

    def body(self, name: str) -> NameScope:
        """Return the scope ``name`` for the body of a loop or branch in this scope."""
        parts = tuple(name.split("/"))
        return replace(self, parts=parts, module=parts)

    @property
    def is_model(self) -> bool:
        """Whether the innermost module is the model or contains all its layers."""
        return self.own == _MODEL

    @property
    def prefix(self) -> str:
        return "/".join(self.parts)
