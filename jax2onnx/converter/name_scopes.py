# jax2onnx/converter/name_scopes.py

"""Name the nodes and values of an equation after its place in the JAX program."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import functools
from typing import Any, Final

import jax

from jax2onnx.plugins._optional_libraries import is_usable

from .source_names import SourceNames, active_source_names

# In a scope of module_call_scopes, this character separates the path of the module
# from the scope that an inner Flax Linen module enters. No other scope contains it.
_SEPARATOR: Final[str] = "\x1f"
# Ends the scope of a function that is called, for example under ``jax.jit``.
_CALL: Final[str] = "()"

# Path of the module whose call is being traced.
_CALLED_MODULE: ContextVar[str] = ContextVar("jax2onnx_called_module", default="")


def _relative(path: str, enclosing: str) -> str:
    if path == enclosing:
        return ""
    return path.removeprefix(f"{enclosing}.") if enclosing else path


def bound_method(stored: Any, instance: object) -> Any:
    """The method of ``instance`` for what its class stores: a function, a static
    method or any other object that can be called."""
    bind = getattr(type(stored), "__get__", None)
    return stored if bind is None else bind(stored, instance, type(instance))


def _scoped_call(original: Any, names: SourceNames) -> Callable[..., Any]:
    @functools.wraps(original)
    def call(self: Any, /, *args: Any, **kwargs: Any) -> Any:
        bound = bound_method(original, self)
        path = names.name(self) or _CALLED_MODULE.get()
        scope = _relative(path, _CALLED_MODULE.get()) + _SEPARATOR + _inner_scope(self)
        if scope == _SEPARATOR:
            return bound(*args, **kwargs)
        with inside_module(path), jax.named_scope(scope):
            return bound(*args, **kwargs)

    return call


def linen_scope(module: Any) -> str | None:
    """The scope that a Flax Linen module enters when it is called."""
    if not is_usable("flax"):
        return None
    from flax import linen

    if not isinstance(module, linen.Module):
        return None
    return module.name or type(module).__name__


def _inner_scope(module: Any) -> str:
    """The scope of the Flax Linen module that a Flax NNX module wraps, if it does."""
    scopes = [scope for part in vars(module).values() if (scope := linen_scope(part))]
    return scopes[0] if len(scopes) == 1 else ""


def model_scope(names: SourceNames) -> str | None:
    """The scope of the exported model, if it is a Flax Linen model.

    Linen names a model after its class, which would be a part of every name.
    """
    models: dict[tuple[str, ...], str] = {}
    for value in names.objects:
        if (scope := linen_scope(value)) is None:
            continue
        place = names.place(value)
        # The parts of a model come after the model.
        if place is not None and not any(
            place[: len(model)] == model for model in models
        ):
            models[place] = scope
    return next(iter(models.values())) if len(models) == 1 else None


def linen_path(module: Any) -> str | None:
    """Path of a running Flax Linen module, such as ``encoder.layers_0``.

    Linen creates its modules during the call. The exported callable does not hold
    them.
    """
    if linen_scope(module) is None or module.scope is None:
        return None
    return ".".join(module.path) or None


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
def inside_module(path: str) -> Iterator[None]:
    """Name the modules that are called inside relative to the one at ``path``."""
    token = _CALLED_MODULE.set(path)
    try:
        yield
    finally:
        _CALLED_MODULE.reset(token)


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
            setattr(owner, "__call__", _scoped_call(original, names))
        yield
    finally:
        for owner, original in originals:
            setattr(owner, "__call__", original)


def _common_module(paths: Iterable[str]) -> str:
    """The innermost module that holds all arrays, such as ``layers.0``."""
    modules = [path.split(".")[:-1] for path in paths]
    if not modules:
        return ""
    common: list[str] = []
    for parts in zip(*modules):
        if len(set(parts)) != 1:
            break
        common.append(parts[0])
    return ".".join(common)


@dataclass(frozen=True)
class NameScope:
    """The named scopes around an equation, from the outermost to the innermost.

    They come from ``jax.named_scope``, from the calls of modules and of
    transformed functions, and from the module that holds the arrays which the
    equation reads. The last one covers functions with parameter dictionaries.
    """

    parts: tuple[str, ...] = ()
    # The scope that the innermost Flax Linen module enters itself, or _CALL if the
    # innermost scope is a function.
    own: str = ""

    def enter(
        self, scopes: Iterable[str], array_paths: Iterable[str], model: str = ""
    ) -> NameScope:
        """Return the scope of an equation inside this one.

        ``model`` is the scope that the Flax Linen model around the equation enters.
        """
        scope = self
        for name in scopes:
            scope = scope._inside(name, model)
        return scope.at(_common_module(array_paths))

    def _inside(self, name: str, model: str) -> NameScope:
        # Equinox enters a scope with the type of a layer, which names no layer.
        if not name or name.startswith("eqx."):
            return self
        path, is_module, inner = name.partition(_SEPARATOR)
        if is_module:
            return NameScope((*self.parts, path) if path else self.parts, inner)
        # The private helpers of a function or module add nothing to its name.
        if name.endswith(_CALL):
            if name.startswith("_") and self.own == _CALL:
                return self
            function = name.removesuffix(_CALL).strip("_")
            return NameScope((*self.parts, function), _CALL)
        name = name.removesuffix(".<lambda>")
        # A Linen module ``encoder`` enters ``encoder.attend`` for its own method and
        # once more ``encoder`` for the method of its base class.
        for own in (self.own, model):
            method = _relative(name, own)
            if not method or (method != name and method.startswith("_")):
                return replace(self, own=own)
            if method != name:
                return NameScope((*self.parts, method), own)
        return NameScope((*self.parts, name), name)

    def at(self, module: str) -> NameScope:
        """Return the scope of a module or function, which this one may contain."""
        rest = module
        for part in self.parts:
            if f"{part}.".startswith(f"{rest}."):
                return self  # The module is around this scope.
            rest = _relative(rest, part)
        name = rest.rpartition(".")[2]
        # The path of a Linen variable can start with the name of a dictionary.
        if name in ("", self.own):
            return self
        return NameScope((*self.parts, rest), name)

    def call(self, path: str) -> NameScope:
        """Return the scope for a call of the module or function at ``path``."""
        rest = path
        for end, part in enumerate(self.parts, 1):
            if rest == part:
                # What follows comes from arrays, which are parts of the module.
                return replace(self, parts=self.parts[:end])
            rest = _relative(rest, part)
        return self.at(path)

    def body(self, name: str) -> NameScope:
        """Return the scope ``name`` for the body of a loop or branch in this scope."""
        return replace(self, parts=tuple(name.split("/")))

    @property
    def prefix(self) -> str:
        return "/".join(self.parts)
