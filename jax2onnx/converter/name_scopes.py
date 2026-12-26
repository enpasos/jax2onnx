# jax2onnx/converter/name_scopes.py

"""Name the nodes and values of an equation after its place in the JAX program."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import functools
from typing import Any, Final

import jax

from jax2onnx.plugins._optional_libraries import is_usable

from .source_names import SourceNames, active_source_names

# The variables of a Flax Linen module are in collections, which name no module.
_LINEN_COLLECTIONS: Final[frozenset[str]] = frozenset(
    {"params", "batch_stats", "cache", "intermediates"}
)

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
        path = names.path(self) or ""
        name = _relative(path, _CALLED_MODULE.get())
        if not path or not name:
            return bound(*args, **kwargs)
        with inside_module(path), jax.named_scope(name):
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


def linen_path(module: Any) -> str | None:
    """Path of a running Flax Linen module, such as ``encoder.layers_0``.

    Linen creates its modules during the call. The exported callable does not hold
    them.
    """
    scope = linen_scope(module)
    if scope is None or module.scope is None:
        return None
    return ".".join(module.path) or scope


def without_collection(path: str) -> str:
    """The path of an array inside the Flax Linen module that holds it.

    For ``variables.params.encoder.kernel``, this is ``encoder.kernel``.
    """
    parts = path.split(".")
    for index, part in enumerate(parts[:-1]):
        if part in _LINEN_COLLECTIONS and parts[index + 1] not in _LINEN_COLLECTIONS:
            return ".".join(parts[index + 1 :])
    return path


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

    def enter(self, scopes: Sequence[str], array_paths: Iterable[str]) -> NameScope:
        """Return the scope of an equation inside this one."""
        parts = list(self.parts)
        for scope in scopes:
            # Equinox enters a scope with the type of a layer, which names no layer.
            # A module that calls the method of its base class enters its scope twice.
            if not scope.startswith("eqx.") and scope not in parts[-1:]:
                parts.append(scope)
        return NameScope(tuple(parts)).at(_common_module(array_paths))

    def at(self, module: str) -> NameScope:
        """Return the scope of a module or function, which this one may contain."""
        if not module:
            return self
        # A Linen scope has the name of a module but not the path of its arrays.
        # In a method, it is ``encoder.encode``.
        in_linen = without_collection(module) if self.parts else module
        for path in (module, in_linen):
            for start in range(len(self.parts)):
                entered = ".".join(self.parts[start:])
                if path == entered or path.startswith(f"{entered}."):
                    rest = _relative(path, entered)
                    return NameScope((*self.parts, rest)) if rest else self
        name = module.rpartition(".")[2]
        if self.parts and (
            name in _LINEN_COLLECTIONS or name == self.parts[-1].partition(".")[0]
        ):
            return self
        return NameScope((*self.parts, in_linen))

    def call(self, path: str) -> NameScope:
        """Return the scope for a call of the module or function at ``path``."""
        for end in range(len(self.parts), 0, -1):
            if any(".".join(self.parts[start:end]) == path for start in range(end)):
                # What follows comes from arrays, which are parts of the module.
                return NameScope(self.parts[:end])
        return self.at(path)

    @property
    def prefix(self) -> str:
        return "/".join(self.parts)
