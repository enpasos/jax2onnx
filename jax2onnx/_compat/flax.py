# jax2onnx/_compat/flax.py

"""Access to Flax internals for which Flax has no public API.

Flax NNX lets a module change its variables only at the trace level that created
them. An export traces a model that was created outside of the trace, so it has
to move the model to its own level and to restore the model afterwards. It also
restores Flax Linen modules, because an ONNX function can be traced several times.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any, Final, TypeAlias
import weakref

from flax import linen, nnx
from flax.core import Scope
from flax.errors import TraceContextError
from flax.nnx.tracers import TraceState

NnxObject: TypeAlias = "nnx.Variable[Any] | nnx.Pytree"


def current_trace_level() -> TraceState:
    """The level that Flax assigns to an object created now."""
    return TraceState()


def _check_level(level: TraceState, target: object) -> None:
    if not level.is_valid():
        name = type(target).__name__
        raise TraceContextError(f"Cannot mutate {name} from a different trace level")


class SavedVariable:
    """A variable with the value and the trace level that it has now.

    ``insert`` lets a trace start with another value.
    """

    def __init__(self, variable: nnx.Variable[Any]) -> None:
        self.variable = variable
        self.value: Any = variable.get_raw_value()
        self._original = self.value
        self._level = variable._trace_state
        self._metadata = variable._var_metadata
        self._metadata_items = dict(self._metadata)

    def set_level(self, level: TraceState) -> None:
        object.__setattr__(self.variable, "_trace_state", level)

    def set_value(self, value: Any) -> None:
        object.__setattr__(self.variable, "_raw_value", value)

    def start(self, key: None) -> Any:
        return self.value

    def insert(self, key: None, value: Any) -> None:
        self.value = value
        self.set_value(value)

    def assign(self, value: Any) -> None:
        """Assign a value where the variable may be changed, as Flax does."""
        _check_level(self._level, self.variable)
        self.set_value(value)

    def restore(self) -> None:
        self.set_level(self._level)
        self.insert(None, self._original)
        self._metadata.clear()
        self._metadata.update(self._metadata_items)
        object.__setattr__(self.variable, "_var_metadata", self._metadata)


class SavedModule:
    """A module, or another NNX pytree, with the attributes that it has now.

    ``insert`` lets a trace start with another value of an attribute.
    """

    # Tells for each attribute whether it is a part of the state. Flax replaces it when
    # a module gets or loses an attribute.
    KINDS: Final[str] = "_pytree__nodes"

    def __init__(self, module: nnx.Pytree) -> None:
        self.module = module
        self._original = dict(vars(module))
        self._attributes = self._original
        self._state = module._pytree__state
        self._level = self._state._trace_state

    @staticmethod
    def _public(attributes: dict[str, Any]) -> dict[str, Any]:
        # An nnx.List has its indices as attribute names.
        return {
            name: value
            for name, value in attributes.items()
            if not str(name).startswith("_pytree__")
        }

    @property
    def attributes(self) -> dict[str, Any]:
        """The attributes when the trace starts."""
        return self._public(self._attributes)

    @property
    def current_attributes(self) -> dict[str, Any]:
        return self._public(vars(self.module))

    @property
    def new_kinds(self) -> Any | None:
        kinds = vars(self.module).get(self.KINDS)
        return None if kinds is self._attributes.get(self.KINDS) else kinds

    def set_level(self, level: TraceState) -> None:
        self._state._trace_state = level

    def start(self, name: str) -> Any:
        return self._attributes[name]

    def insert(self, name: str, value: Any) -> None:
        changed = {name: value}
        if self.KINDS in self._attributes:
            # Flax allows no array in an attribute that it regards as static.
            kinds = self._attributes[self.KINDS]
            changed[self.KINDS] = kinds.update({name: True})
        self._attributes = {**self._attributes, **changed}
        vars(self.module).update(changed)

    def assign(self, name: str, value: Any) -> None:
        """Assign an attribute where the module may be changed, as Flax does."""
        _check_level(self._level, self.module)
        vars(self.module)[name] = value

    def remove(self, name: str) -> None:
        _check_level(self._level, self.module)
        del vars(self.module)[name]

    def restore(self) -> None:
        self.set_level(self._level)
        self._attributes = self._original
        attributes = vars(self.module)
        attributes.clear()
        attributes.update(self._original)


def is_length(module: object, name: str) -> bool:
    """Whether an attribute is the number of entries that Flax keeps for a list."""
    return isinstance(module, nnx.List) and name == "_length"


class _WeakModules:
    """The values of a dictionary; modules among them are not kept alive.

    Flax uses a copy of a module again as long as something else holds it.
    """

    def __init__(self, items: Mapping[Any, Any]) -> None:
        self._items = {
            key: weakref.ref(value) if isinstance(value, linen.Module) else value
            for key, value in items.items()
        }

    def existing(self) -> dict[Any, Any]:
        values = {
            key: value() if isinstance(value, weakref.ref) else value
            for key, value in self._items.items()
        }
        return {key: value for key, value in values.items() if value is not None}


_LinenContents: TypeAlias = tuple[dict[str, Any], dict[str, Any], dict[str, set[Any]]]


class SavedLinenModule:
    """A bound Flax Linen module with what its ``setup`` and its calls change."""

    def __init__(self, module: linen.Module, *, runs_setup: bool = False) -> None:
        self._module = module
        self._attributes, self._state, self._taken = self.contents()
        self._children = _WeakModules(self._state.pop("children"))
        if runs_setup:  # Let Flax run it again.
            self._state["in_setup"] = False

    def contents(self) -> _LinenContents:
        """The attributes, the internal state, and the names in the scope."""
        attributes = dict(vars(self._module))
        state = self._copied(vars(attributes["_state"]))
        taken = self._module.scope.reservations
        return attributes, state, {name: set(uses) for name, uses in taken.items()}

    @staticmethod
    def _copied(state: Mapping[str, Any]) -> dict[str, Any]:
        return {
            name: dict(value) if isinstance(value, dict) else value
            for name, value in state.items()
        }

    def assign(self, contents: _LinenContents) -> None:
        attributes, state, taken = contents
        current = vars(self._module)
        current.clear()
        current.update(attributes)
        # It stays the same object, because others can hold it, and it the children.
        attributes["_state"].__dict__.update(self._copied(state))
        names = self._module.scope.reservations
        names.clear()
        names.update((name, set(uses)) for name, uses in taken.items())

    def restore(self) -> None:
        state = {**self._state, "children": self._children.existing()}
        self.assign((self._attributes, state, self._taken))


def _adopted_modules(root: Scope) -> MutableMapping[Any, linen.Module]:
    """The copies that Flax has made of modules which a program passes to others."""
    # The current version of Flax keeps them in the scope of the model.
    everywhere = getattr(linen.module, "_caches", None)
    if everywhere is None:
        adopted = getattr(root, "_submodule_adoption_cache", None)
    else:
        adopted = everywhere.get(root)
    return {} if adopted is None else adopted


def is_adopted(module: linen.Module) -> bool:
    """Whether Flax has made this copy of a module that a program passes to others."""
    return any(copy is module for copy in _adopted_modules(module.scope.root).values())


def are_calls_observed() -> bool:
    """Whether the program wants to know, or to replace, what Flax Linen methods return.

    That is what ``capture_intermediates=True`` and ``nn.intercept_methods`` are for.
    jax2onnx has interceptors of its own, which do not change a result.
    """
    recorders = linen.module._context.capture_stack
    return bool(recorders and recorders[-1]) or any(
        not str(getattr(interceptor, "__module__", None)).startswith("jax2onnx.")
        for interceptor in linen.module._global_interceptor_stack
    )


def call_method(
    module: linen.Module, method: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    """Call ``method`` as Flax calls the methods of a module, which it wraps for that."""
    return module._call_wrapped_method(method, args, kwargs)


def has_layers(module: linen.Module) -> bool:
    """Whether a module that a plugin replaces calls other modules in Flax."""
    kinds = (linen.MultiHeadDotProductAttention, linen.SpectralNorm, linen.WeightNorm)
    return isinstance(module, kinds)


def running_modules() -> list[linen.Module]:
    """The Flax Linen modules with a method that runs now.

    A new module becomes a part of the last one.
    """
    stack = linen.module._context.module_stack
    return [module for module in stack if module is not None]


def number_of_draws(root: Scope) -> int:
    """How often the modules of a Flax Linen model have drawn random numbers."""

    def total(counters: Mapping[Any, Any]) -> int:
        return sum(
            total(value) if isinstance(value, dict) else value
            for value in counters.values()
        )

    return total(root.rng_counters)


class SavedLinenScope:
    """What the modules of a bound Flax Linen model share, besides the variables."""

    def __init__(self, root: Scope) -> None:
        self._root = root
        # Those of a call. The numbers that ``setup`` draws are the same in every call.
        self.draws = -number_of_draws(root)
        self._counters, adopted = self.contents()
        self._adopted = _WeakModules(adopted)

    @property
    def has_drawn(self) -> bool:
        """Whether a call has drawn random numbers since then."""
        return self.draws + number_of_draws(self._root) != 0

    def contents(self) -> tuple[dict[Any, Any], dict[Any, linen.Module]]:
        """The counters of the random numbers, and the copies of passed modules."""

        def copied(counters: Mapping[Any, Any]) -> dict[Any, Any]:
            return {
                key: copied(value) if isinstance(value, dict) else value
                for key, value in counters.items()
            }

        return copied(self._root.rng_counters), dict(_adopted_modules(self._root))

    def had(self, module: linen.Module) -> bool:
        """Whether ``module`` was among the copies."""
        return any(copy is module for copy in self._adopted.existing().values())

    def assign(self, contents: tuple[dict[Any, Any], dict[Any, linen.Module]]) -> None:
        """Write ``contents``. A counter that is not among them is new; it starts at 0."""

        def write(counters: dict[Any, Any], values: Mapping[Any, Any]) -> None:
            # The scopes hold these nested dictionaries, so they stay the same objects.
            for key, value in counters.items():
                if isinstance(value, dict):
                    write(value, values.get(key, {}))
                else:
                    counters[key] = values.get(key, 0)

        counters, modules = contents
        write(self._root.rng_counters, counters)
        adopted = _adopted_modules(self._root)
        adopted.clear()
        adopted.update(modules)

    def restore(self) -> None:
        self.assign((self._counters, self._adopted.existing()))


@dataclass(frozen=True)
class SavedDictionary:
    """A dictionary with the entries that it has now. It stays the same object.

    ``insert`` lets a trace start with another value of an entry.
    """

    dictionary: dict[str, Any]
    entries: dict[str, Any]
    scope: Scope
    path: tuple[str, ...] | None  # of its variables; None if it holds collections
    collection: str = ""
    inserted: dict[str, Any] = field(default_factory=dict)
    set_up: dict[str, Any] = field(default_factory=dict)  # Written by ``setup``.

    @property
    def before(self) -> dict[str, Any]:
        """The entries that the call finds."""
        return {**self.entries, **self.set_up, **self.inserted}

    def start(self, name: str) -> Any:
        return self.before.get(name)

    def insert(self, name: str, value: Any) -> None:
        self.inserted[name] = self.dictionary[name] = value

    def take_out(self) -> set[str]:
        """Undo ``insert`` for the values that are still there; return their names."""
        current = self.dictionary
        names = {n for n, value in self.inserted.items() if current.get(n) is value}
        for name in names:
            del self.inserted[name]
        before = self.before
        for name in names:
            if name in before:
                current[name] = before[name]
            else:  # It is a variable that ``setup`` creates.
                del current[name]
        return names

    def write(self) -> None:
        self.inserted.clear()
        self.set_up.clear()
        self.dictionary.clear()
        self.dictionary.update(self.entries)


class SavedLinenVariables:
    """The variables of bound Flax Linen modules, which a call can create or change.

    They are in nested dictionaries, one for each module and collection. The scope of a
    module refers to those that belong to it.
    """

    def __init__(self) -> None:
        self._scopes: dict[int, Scope] = {}
        self._saved: dict[int, SavedDictionary] = {}

    def add(self, scope: Scope) -> list[SavedDictionary]:
        """Remember the variables of a module and of those around it.

        Return the dictionaries that were not known.
        """
        added: list[Scope] = []
        outer: Scope | None = scope
        while outer is not None and id(outer._variables) not in self._scopes:
            self._scopes[id(outer._variables)] = outer
            added.append(outer)
            outer = outer.parent
        new = [
            saved
            for saved in self._dictionaries(added)
            if id(saved.dictionary) not in self._saved
        ]
        self._saved.update((id(saved.dictionary), saved) for saved in new)
        return new

    @staticmethod
    def _dictionaries(scopes: Iterable[Scope]) -> list[SavedDictionary]:
        found: dict[int, SavedDictionary] = {}

        def add(
            values: dict[str, Any], scope: Scope, path: tuple[str, ...], kind: str
        ) -> None:
            if id(values) in found:
                return
            saved = SavedDictionary(values, dict(values), scope, path, kind)
            found[id(values)] = saved
            for name, value in values.items():
                if isinstance(value, dict):
                    add(value, scope, (*path, name), kind)

        for scope in scopes:
            collections = scope._variables
            found[id(collections)] = SavedDictionary(
                collections, dict(collections), scope, None
            )
            for name, values in collections.items():
                if scope.is_mutable_collection(name) and isinstance(values, dict):
                    add(values, scope, scope.path, name)
        return list(found.values())

    def contents(self) -> list[SavedDictionary]:
        """The dictionaries that the modules can use now, also the new ones."""
        return self._dictionaries(self._scopes.values())

    @property
    def saved(self) -> list[SavedDictionary]:
        """The dictionaries that existed before the trace."""
        return list(self._saved.values())

    def before(self, dictionary: dict[str, Any]) -> dict[str, Any]:
        """The entries of ``dictionary`` that the call finds, if it is not new."""
        saved = self._saved.get(id(dictionary))
        return {} if saved is None else saved.before

    def restore(self) -> None:
        for saved in self._saved.values():
            saved.write()
