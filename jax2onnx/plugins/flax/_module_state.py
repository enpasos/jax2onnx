# jax2onnx/plugins/flax/_module_state.py

"""Trace Flax modules that write to their own variables.

NNX modules are Python objects with state. Transforms such as ``nnx.jit``,
``nnx.remat`` and ``nnx.scan`` write every variable of a module back after the
call, changed or not, and Flax allows this only at the trace level that created
the module. The export therefore takes the modules of the exported callable into
its trace, finds the arrays that the call replaced, and restores the modules.
``_carried_state`` makes these arrays inputs and outputs of the exported model.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import functools
import itertools
import operator
from typing import Any, ClassVar, Final, TypeAlias

from flax import linen, nnx
from flax.core import Scope
from flax.errors import TraceContextError
import jax
from jax.tree_util import DictKey, tree_flatten_with_path
import numpy as np

from jax2onnx._compat.flax import (
    SavedDictionary,
    SavedLinenModule,
    SavedLinenScope,
    SavedLinenVariables,
    SavedModule,
    SavedVariable,
    current_trace_level,
    is_adopted,
    is_length,
    number_of_draws,
    running_modules,
)
from jax2onnx._compat.jax import (
    ClosedJaxpr,
    Jaxpr,
    Primitive,
    Tracer,
    atom_position,
    computed_constant,
    constant_atom,
    current_trace,
    forwarded_atom,
    in_trace,
    live_equations,
)
from jax2onnx.converter.faithfulness import UnfaithfulExportError
from jax2onnx.converter.pytree_io import keep_order, path_name
from jax2onnx.converter.source_names import SourceNames, active_source_names
from jax2onnx.plugins._module_state import CallState as CallStateProtocol
from jax2onnx.plugins._module_state import make_call_jaxpr, name_in_errors
from jax2onnx.plugins.jax.random._prng_mode import random_choices

_DOCS: Final[str] = (
    "https://enpasos.github.io/jax2onnx/user_guide/faithful_inference/"
    "#state-that-changes"
)
ONCE_CHOICE: Final[str] = (
    "if only the first call creates or changes this state, call the model once before "
    "the export"
)
_WRITE_CHOICE: Final[str] = (
    "write the new value into the variable that the module has, for example "
    "self.total[...] = value, instead of creating another variable"
)
_CLONE_CHOICE: Final[str] = (
    "export the module itself, or use a copy of it inside the exported function: "
    "nnx.clone(module)"
)
FUNCTIONAL_CHOICE: Final[str] = (
    f"return the new state as a result of the exported function: {_DOCS}"
)


# Marks the counter of a random stream in a trace, to find out whether a result
# depends on it. The marks are removed before the trace is converted.
_RANDOM_COUNT: Final[Primitive] = Primitive("nnx.random_count")
_RANDOM_COUNT.def_abstract_eval(lambda count, *, index: count)
_RANDOM_COUNT.def_impl(lambda count, *, index: count)


# A dictionary with more entries is a table, such as the words that a model knows.
_MAX_ENTRIES: Final[int] = 10_000
# The collections of Flax Linen for values that a program only wants to look at.
_RECORDED: Final[frozenset[str]] = frozenset({"intermediates"})


_Path: TypeAlias = tuple[Any, ...]


@dataclass(frozen=True)
class Place:
    """Where the watched objects hold an array.

    Every trace watches the objects in the same order, so their numbers identify them. A
    copy of the model, such as the one with declared state, is new in every trace.
    """

    holder: int
    key: Any  # the attribute of a module, or the key in a dictionary or list
    path: _Path  # of the array in the value under this key


@dataclass(frozen=True)
class _Named:
    """A part of a model with its names."""

    names: SourceNames

    @property
    def place(self) -> tuple[str, ...]:
        """The parts of the path from the exported function."""
        raise NotImplementedError

    @property
    def name(self) -> str:
        """The path in the model; ``state`` for a variable that is the whole model."""
        return self.names.state_name(self.place) or "state"

    @property
    def path_in_graph(self) -> str:
        """The path that a weight at this place has inside of the exported model."""
        return ".".join(self.names.path_in_model(self.place))


@dataclass(frozen=True)
class Location(_Named):
    """The name of a part of a model, and the module that it belongs to."""

    COPY_CHOICE: ClassVar[str] = (
        "if every run may start with the present state, use a copy of the model in the "
        "exported function, for example lambda x: nnx.clone(model)(x)"
    )

    owner: nnx.Variable[Any] | nnx.Pytree
    parts: tuple[Any, ...] = ()  # from the owner to the part

    @property
    def place(self) -> tuple[str, ...]:
        inner = ".".join(map(str, self.parts)).split(".")
        return (*(self.names.place(self.owner) or ()), *filter(None, inner))

    @property
    def operation(self) -> str:
        """Describe the innermost module around the part."""
        return _owner_of(self.owner, self.names)

    @property
    def is_training(self) -> bool:
        """Whether ``model.eval()`` would keep this state from changing."""
        flag = {nnx.BatchStat: "use_running_average", nnx.RngCount: "deterministic"}
        name = flag.get(type(self.owner))
        if name is None:
            return False
        return getattr(_module_around(self.owner, self.names)[0], name, None) is False

    def inside(self, path: _Path) -> Location:
        return replace(self, parts=(*self.parts, path_name(path)))


@dataclass(frozen=True)
class LinenLocation(_Named):
    """The name of a Flax Linen variable, and the module that it belongs to."""

    COPY_CHOICE: ClassVar[str] = (
        "if every run may start with the present state, call the model with its "
        "variables in the exported function: model.apply(variables, x, mutable=...)"
    )

    module: linen.Module  # a bound module of the model
    path: tuple[str, ...]  # of the variable, as Flax gives it

    @property
    def place(self) -> tuple[str, ...]:
        start = tuple(self.module.scope.path)
        if self.path[: len(start)] != start:
            return self.path
        return (*(self.names.place(self.module) or ()), *self.path[len(start) :])

    @property
    def operation(self) -> str:
        modules = {
            tuple(module.scope.path): type(module).__name__
            for module in (*self.names.objects, self.module)
            if isinstance(module, linen.Module) and module.scope is not None
        }
        for length in range(len(self.path), -1, -1):
            if (kind := modules.get(self.path[:length])) is not None:
                place = ".".join(self.path[:length])
                return f"{kind} at '{place}'" if place else kind
        return "The function"

    def inside(self, path: _Path) -> LinenLocation:
        name = path_name(path)
        return replace(self, path=(*self.path, name)) if name else self


@dataclass(frozen=True)
class Assignment:
    """A new array in a watched object. The trace tells later whether its value is new."""

    location: Location | LinenLocation
    # It is None if the next call does not find the array at the place of an old one.
    place: Place | None
    old: Any  # None if it is an array of the trace
    random_count: int | None = None


def changed_structure(
    location: Location | LinenLocation, choice: str = ONCE_CHOICE
) -> UnfaithfulExportError:
    """The error for a state that is not the same arrays with new values."""
    return UnfaithfulExportError(
        location.operation,
        f"it creates or replaces its state '{location.name}' while it runs. The exported "
        "model can only carry numbers, and arrays with a fixed shape, from one run to "
        "the next.",
        [choice, location.COPY_CHOICE, FUNCTIONAL_CHOICE],
    )


def used_counters(jaxpr: Jaxpr, results: int) -> set[int]:
    """The marked counters that the first ``results`` results depend on."""
    return {
        eqn.params["index"]
        for eqn in live_equations(jaxpr, results)
        if eqn.primitive is _RANDOM_COUNT
    }


def without_marks(closed: ClosedJaxpr) -> ClosedJaxpr:
    """Remove the marks of the counters."""
    jaxpr = closed.jaxpr
    sources = {
        id(eqn.outvars[0]): eqn.invars[0]
        for eqn in jaxpr.eqns
        if eqn.primitive is _RANDOM_COUNT
    }
    if not sources:
        return closed

    def unmarked(atoms: Sequence[Any]) -> list[Any]:
        return [sources.get(id(atom), atom) for atom in atoms]

    equations = [
        eqn.replace(invars=unmarked(eqn.invars))
        for eqn in jaxpr.eqns
        if eqn.primitive is not _RANDOM_COUNT
    ]
    return without_unused_constants(
        closed.replace(
            jaxpr=jaxpr.replace(eqns=equations, outvars=unmarked(jaxpr.outvars))
        )
    )


def without_unused_constants(closed: ClosedJaxpr) -> ClosedJaxpr:
    """Remove the constants that nothing reads."""
    jaxpr = closed.jaxpr
    read = {id(atom) for eqn in jaxpr.eqns for atom in eqn.invars}
    read.update(id(atom) for atom in jaxpr.outvars)
    constants = [
        (var, value)
        for var, value in zip(jaxpr.constvars, closed.consts)
        if id(var) in read
    ]
    jaxpr = jaxpr.replace(constvars=[var for var, _ in constants])
    return ClosedJaxpr(jaxpr, [value for _, value in constants])


_REMOVED: Final[object] = object()  # An attribute or entry that does not exist.


def _is_object(value: object) -> bool:
    return isinstance(value, (nnx.Variable, nnx.Pytree))


def _is_array(value: object) -> bool:
    return isinstance(value, (jax.Array, np.ndarray))


def _is_number(value: object) -> bool:
    """Whether JAX computes with ``value`` as with an array."""
    if type(value) is int:
        limits = np.iinfo(jax.dtypes.canonicalize_dtype(int))
        return bool(limits.min <= value <= limits.max)
    return type(value) in (bool, float, complex) or isinstance(
        value, (np.number, np.bool_)
    )


def _equal(first: object, second: object) -> bool:
    try:
        return type(first) is type(second) and bool(first == second)
    except (TypeError, ValueError):
        return False


def _holds_itself(value: object, outer: tuple[object, ...] = ()) -> bool:
    """Whether a dictionary or list is a part of itself, which JAX cannot flatten."""
    if not isinstance(value, (dict, list, tuple)):
        return False
    if any(value is container for container in outer):
        return True
    parts = value.values() if isinstance(value, dict) else value
    return any(_holds_itself(part, (*outer, value)) for part in parts)


def _new_arrays(old: object, new: object) -> list[tuple[_Path, Any, Any]] | None:
    """The replaced arrays with their places in ``old``.

    It is ``None`` if ``new`` differs in another way. An array in a new entry of a
    dictionary or list replaces ``None``.
    """
    if _holds_itself(old) or _holds_itself(new):
        return None
    old_leaves, old_tree = tree_flatten_with_path(old, is_leaf=_is_object)
    new_leaves, new_tree = tree_flatten_with_path(new, is_leaf=_is_object)
    partners = dict(old_leaves)
    if old_tree != new_tree and (
        len(old_leaves) == len(new_leaves)
        or not partners.keys() <= {path for path, _ in new_leaves}
    ):
        return None
    replaced: list[tuple[_Path, Any, Any]] = []
    for path, after in new_leaves:
        before = partners.get(path)
        if before is after:
            continue
        if _is_array(after) or (_is_number(after) and _is_array(before)):
            replaced.append((path, before, after))
        elif _is_object(before) or _is_object(after):
            return None
        elif not _equal(before, after):
            if not (_is_number(before) and _is_number(after)):
                return None
            replaced.append((path, before, after))
    return replaced


def with_array(value: Any, path: _Path, array: Any) -> Any:
    """Return ``value`` with ``array`` at ``path``; the containers around it are new."""
    if not path:
        return array
    parts, structure = tree_flatten_with_path(value, is_leaf=lambda x: x is not value)
    replaced = [
        with_array(part, path[1:], array) if place == path[:1] else part
        for place, part in parts
    ]
    return keep_order(value, jax.tree.unflatten(structure, replaced))


def _arrays(value: object) -> list[Any]:
    """The arrays in a new entry of a dictionary or list."""
    if _holds_itself(value):
        return []
    return list(filter(_is_array, jax.tree.leaves(value, is_leaf=_is_object)))


def same_constant(first: Any, second: Any) -> bool:
    """Whether an old value is the same as a constant of the trace."""
    if first is second:
        return True
    if _is_number(first):
        # JAX gives a Python number a type.
        first = np.asarray(first, jax.dtypes.canonicalize_dtype(type(first)))
    if not _is_array(first) or isinstance(first, Tracer):
        return False
    if first.shape != second.shape or first.dtype != second.dtype:
        return False
    if jax.dtypes.issubdtype(first.dtype, jax.dtypes.prng_key):
        first, second = jax.random.key_data(first), jax.random.key_data(second)
    return bool(np.array_equal(np.asarray(first), np.asarray(second)))


def _holds_tracers(value: object) -> bool:
    leaves = jax.tree.leaves(value, is_leaf=_is_object)
    return any(isinstance(leaf, Tracer) or _is_object(leaf) for leaf in leaves)


def _contains(value: object, part: object) -> bool:
    """Whether an attribute is ``part`` or a collection with it."""
    collections: dict[int, object] = {}
    pending = [value]
    while pending:
        value = pending.pop()
        if value is part:
            return True
        if isinstance(value, (Mapping, list, tuple)) and id(value) not in collections:
            collections[id(value)] = value
            pending.extend(value.values() if isinstance(value, Mapping) else value)
    return False


def entries_of(container: dict[Any, Any] | list[Any]) -> dict[Any, Any]:
    """The entries of a dictionary or list, those of a list by their positions.

    The methods of a subclass are not used, because they can have side effects.
    """
    if isinstance(container, dict):
        return dict(dict.items(container))
    return dict(enumerate(list.__iter__(container)))


class SavedContainer:
    """A dictionary or list in a variable or module, with the content that it has now.

    A program can change it in place. It stays the same object, because others hold it.
    ``insert`` lets a trace start with another entry.
    """

    def __init__(
        self,
        container: dict[Any, Any] | list[Any],
        owner: nnx.Variable[Any] | nnx.Pytree,
        attribute: str,
        location: Location,
    ) -> None:
        self.container = container
        self.owner = owner
        self.attribute = attribute
        self.location = location
        self.entries = self.contents()
        self._original = self.entries

    def contents(self) -> dict[Any, Any]:
        return entries_of(self.container)

    @property
    def is_changed(self) -> bool:
        old, new = self.entries, self.contents()
        return list(new) != list(old) or not all(
            map(operator.is_, new.values(), old.values())
        )

    @property
    def is_replaced(self) -> bool:
        """Whether the variable or module holds another object instead of it."""
        if isinstance(self.owner, nnx.Variable):
            return not _contains(self.owner.get_raw_value(), self.container)
        return not _contains(vars(self.owner).get(self.attribute), self.container)

    def new_arrays(self) -> list[tuple[Any, _Path, Any, Any]] | None:
        """The keys, places, old and new values of replaced arrays.

        It is ``None`` if other old content has changed. An array in a new or empty entry
        replaces ``_REMOVED``.
        """
        entries = self.contents()
        if not self.entries.keys() <= entries.keys():
            return None
        replaced: list[tuple[Any, _Path, Any, Any]] = []
        for key, after in entries.items():
            before = self.entries.get(key)
            if before is after:
                continue
            if before is None:
                replaced += [(key, (), _REMOVED, array) for array in _arrays(after)]
            elif (arrays := _new_arrays(before, after)) is None:
                return None
            else:
                replaced += [(key, *array) for array in arrays]
        return replaced

    def assign(self, entries: dict[Any, Any]) -> None:
        self.container.clear()
        if isinstance(self.container, dict):
            self.container.update(entries)
        else:
            self.container.extend(entries.values())

    def start(self, key: Any) -> Any:
        return self.entries[key]

    def insert(self, key: Any, value: Any) -> None:
        self.entries = {**self.entries, key: value}
        self.assign(self.entries)

    def reset(self) -> None:
        """Give it the content back that it had when the trace started."""
        if self.is_changed:
            self.assign(self.entries)

    def restore(self) -> None:
        self.entries = self._original
        self.reset()


_Holder: TypeAlias = SavedVariable | SavedModule | SavedContainer | SavedDictionary


# The number of an object, a key in it, its name, and the value under this key.
_Content: TypeAlias = tuple[int, Hashable, Location | LinenLocation, Any]


def _arrays_by_place(contents: Iterable[_Content]) -> dict[Place, tuple[str, Any]]:
    """The arrays and numbers in ``contents``, with their names."""
    return {
        Place(number, key, path): (location.inside(path).name, leaf)
        for number, key, location, value in sorted(contents, key=lambda x: x[0])
        if not _holds_itself(value)
        for path, leaf in tree_flatten_with_path(value, is_leaf=_is_object)[0]
        if _is_array(leaf) or _is_number(leaf)
    }


def _insert(holder: _Holder, place: Place, array: Any) -> None:
    start = holder.start(place.key)
    holder.insert(place.key, with_array(start, place.path, array))


class StateChanges:
    """Compare the modules of a callable before and after one trace of it."""

    def __init__(
        self,
        surrounding: StateChanges | None = None,
        outside: object = None,
        inputs: Mapping[Place, Any] | None = None,
    ) -> None:
        self._surrounding = surrounding
        self._outside = outside  # The trace that continues after this one.
        self._level = current_trace_level()
        self._variables: list[tuple[SavedVariable, SourceNames]] = []
        self._positions: dict[int, int] = {}
        self._modules: list[tuple[SavedModule, SourceNames]] = []
        self._containers: dict[int, SavedContainer] = {}
        # The bound Flax Linen modules that existed before the trace, and the scopes of
        # their models. A call can give a module another scope with the same variables and
        # random numbers. Flax regards the two scopes as equal.
        self._linen: dict[int, SavedLinenModule] = {}
        self._linen_scopes: dict[Scope, SavedLinenScope] = {}
        self._linen_models: dict[Scope, list[tuple[SourceNames, linen.Module]]] = {}
        self.linen_variables = SavedLinenVariables()
        self._linen_locations: dict[int, LinenLocation] = {}
        self._linen_keys: set[int] = set()
        self._linen_without_setup: list[SavedLinenModule] = []
        # The objects that hold arrays, in the order of their numbers.
        self._holders: list[_Holder] = []
        self._numbers: dict[int, int] = {}
        self._inputs: dict[int, list[tuple[Place, Any]]] = {}
        for place, array in (inputs or {}).items():
            self._inputs.setdefault(place.holder, []).append((place, array))
        self.assignments: list[Assignment] = []
        self._watched: set[int] = set()
        # The marked counters of random streams, and their values.
        self._counters: dict[int, tuple[Any, Any]] = {}
        self._initial_counters: set[int] = set()
        self.counts_in_calls: set[int] = set()

    def _hold(self, value: object, holder: _Holder) -> None:
        """Number an object that holds arrays, and put the inputs of the trace into it."""
        number = self._numbers[id(value)] = len(self._holders)
        self._holders.append(holder)
        for place, array in self._inputs.get(number, ()):
            _insert(holder, place, array)

    def _place(self, value: object, key: Any, path: _Path) -> Place:
        """The place of an array, seen from the innermost container that is watched."""
        holder, start = self._numbers[id(value)], 0
        part = self._holders[holder].start(key)
        for position, step in enumerate(path):
            if id(part) in self._containers:
                holder, start = self._numbers[id(part)], position + 1
                key = step.key if isinstance(step, DictKey) else step.idx
            parts = tree_flatten_with_path(part, is_leaf=lambda x: x is not part)[0]
            part = dict(parts)[(step,)]
        return Place(holder, key, path[start:])

    def _mark_counter(self, value: Any, index: int) -> Any:
        marked = _RANDOM_COUNT.bind(value, index=index)
        self._counters[id(marked)] = (marked, value)
        return marked

    def _counter_value(self, value: Any) -> Any:
        """The value behind the mark that a surrounding trace gave a counter."""
        changes = self._surrounding
        while changes is not None:
            if id(value) in changes._counters:
                return changes._counters[id(value)][1]
            changes = changes._surrounding
        return value

    def watch(self, names: SourceNames) -> None:
        """Take the modules of a callable, or of its argument, into the current trace."""
        for value in names.objects:
            if id(value) in self._watched:
                continue
            self._watched.add(id(value))
            saved: SavedVariable | SavedModule
            if isinstance(value, nnx.Variable):
                saved = SavedVariable(value)
                self._watch_containers(saved.value, value, "", Location(names, value))
                self._hold(value, saved)
                if isinstance(value, nnx.RngCount):
                    counter = self._counter_value(saved.value)
                    counter = self._mark_counter(counter, len(self._variables))
                    self._initial_counters.add(id(counter))
                    saved.set_value(counter)
                self._positions[id(value)] = len(self._variables)
                self._variables.append((saved, names))
            elif isinstance(value, nnx.Pytree):
                saved = SavedModule(value)
                for name, attribute in saved.attributes.items():
                    location = Location(names, value, (name,))
                    self._watch_containers(attribute, value, name, location)
                self._hold(value, saved)
                self._modules.append((saved, names))
            else:
                continue
            saved.set_level(self._level)

    def _watch_containers(
        self,
        value: object,
        owner: nnx.Variable[Any] | nnx.Pytree,
        attribute: str,
        location: Location,
    ) -> None:
        """Remember the content of the dictionaries and lists in ``value``."""
        parts: Mapping[Any, object] = {}
        if isinstance(value, tuple):
            parts = dict(enumerate(value))
        elif isinstance(value, (dict, list)) and len(value) <= _MAX_ENTRIES:
            if id(value) not in self._containers:
                saved = SavedContainer(value, owner, attribute, location)
                self._containers[id(value)] = saved
                parts = saved.entries
                self._hold(value, saved)
        for key, part in parts.items():
            inner = replace(location, parts=(*location.parts, key))
            self._watch_containers(part, owner, attribute, inner)

    def is_part(self, value: object) -> bool:
        """Whether ``value`` stays the same object when its content changes."""
        return _is_object(value) or id(value) in self._containers

    def watch_linen(self, names: SourceNames) -> None:
        """Remember the Flax Linen modules that existed before the trace."""
        for module in (*names.objects, *running_modules()):
            if not isinstance(module, linen.Module) or module.scope is None:
                continue
            root = module.scope.root
            self._linen_models.setdefault(root, []).append((names, module))
            if id(module) not in self._linen:
                self._linen[id(module)] = SavedLinenModule(module)
            if root not in self._linen_scopes:
                self._linen_scopes[root] = SavedLinenScope(root)
            for saved in self.linen_variables.add(module.scope):
                self._hold(saved.dictionary, saved)
                if saved.path is not None:
                    location = LinenLocation(names, module, saved.path)
                    self._linen_locations[id(saved.dictionary)] = location
            self._linen_keys.update(id(key.rng) for key in module.scope.rngs.values())

    @property
    def watches_linen(self) -> bool:
        return bool(self._linen)

    def check_draws(self) -> None:
        """Raise an error if a call of a bound Flax Linen model drew random numbers.

        Flax counts the draws in Python and hashes the number, so the count cannot be an
        input of the exported model.
        """
        for root, scope in self._linen_scopes.items():
            if scope.has_drawn:
                _, module = self._linen_models[root][0]
                raise UnfaithfulExportError(
                    type(module).__name__,
                    "this bound Flax Linen model draws other random numbers in each call. "
                    "The exported model would use the same ones each time.",
                    random_choices(
                        "call model.apply in the exported function instead, with the key "
                        "as an argument if each run needs other numbers"
                    ),
                )

    def _saved_linen(self) -> Iterator[SavedLinenModule | SavedLinenScope]:
        yield from self._linen.values()
        yield from self._linen_scopes.values()

    def _kept(self, module: linen.Module) -> linen.Module | None:
        """The module that holds ``module`` and that can be used after the trace, too.

        It existed before, or it is the copy of a module that the program passes to
        several others.
        """
        is_known = module.scope.root in self._linen_scopes
        if id(module) in self._linen or (is_known and is_adopted(module)):
            return module
        parent = module.parent
        if isinstance(parent, linen.Module) and any(
            _contains(value, module) for value in vars(parent).values()
        ):
            return self._kept(parent)
        return None

    def set_up(self, module: linen.Module, setup: Callable[[], Any]) -> Any:
        """Run ``setup`` of a Flax Linen module in the trace that the module is from.

        Flax runs it once, when the module is used for the first time. The module keeps
        the arrays for later calls, when this trace does not exist any more.
        """
        kept = self._kept(module)
        if kept is None:
            return setup()
        if any(
            id(key.rng) not in self._linen_keys for key in module.scope.rngs.values()
        ):
            # A call with nn.jit gives the module random keys that exist only here. A
            # later call has to run ``setup`` again. If it drew numbers, they would be
            # others, so the module keeps the arrays, and JAX rejects their use.
            saved = SavedLinenModule(module, runs_setup=True)
            draws = number_of_draws(module.scope.root)
            result = setup()
            if draws == number_of_draws(module.scope.root):
                self._linen_without_setup.append(saved)
            return result
        if id(module) not in self._linen and (
            id(kept) in self._linen or self._linen_scopes[kept.scope.root].had(kept)
        ):
            self._linen[id(module)] = SavedLinenModule(module, runs_setup=True)
        token = _CHANGES.set(self._surrounding)
        root = module.scope.root
        draws = number_of_draws(root)
        try:
            with in_trace(self._outside), self._state_before_call():
                if self._surrounding is None:
                    return self._first_setup(module, setup)
                return self._surrounding.set_up(module, setup)
        finally:
            _CHANGES.reset(token)
            self._linen_scopes[root].draws -= number_of_draws(root) - draws

    @contextmanager
    def _state_before_call(self) -> Iterator[None]:
        """Let ``setup`` find the present variables, and not the inputs of the trace.

        It runs once, before the first call, which then finds the values that it writes.
        """
        taken = [(saved, saved.take_out()) for saved in self.linen_variables.saved]
        before = [dict(saved.dictionary) for saved, _ in taken]
        try:
            yield
        finally:
            for (saved, names), old in zip(taken, before):
                for name, value in saved.dictionary.items():
                    if value is not old.get(name, _REMOVED):
                        saved.set_up[name] = value
                for place, array in self._inputs.get(
                    self._numbers[id(saved.dictionary)], ()
                ):
                    if place.key in names:
                        _insert(saved, place, array)

    def _first_setup(self, module: linen.Module, setup: Callable[[], Any]) -> Any:
        """Run ``setup``, which cannot use what the call has computed."""
        error: Exception | None = None
        try:
            result = setup()
        except jax.errors.UnexpectedTracerError as unexpected:
            error = unexpected
        else:
            leaves = jax.tree.leaves([*vars(module).values()], is_leaf=_is_object)
            if not any(isinstance(leaf, Tracer) for leaf in leaves):
                return result
        names, _ = self._linen_models[module.scope.root][0]
        raise UnfaithfulExportError(
            LinenLocation(names, module, module.scope.path).operation,
            "its setup uses a value that the call has computed. Flax runs setup only "
            "once, so in JAX all later calls use the value of the first one.",
            [ONCE_CHOICE, LinenLocation.COPY_CHOICE],
        ) from error

    def linen_contents(self) -> list[tuple[SavedLinenModule | SavedLinenScope, Any]]:
        """What the Flax Linen modules and their scopes hold after the call."""
        for module in reversed(self._linen_without_setup):
            module.restore()
        return [(saved, saved.contents()) for saved in self._saved_linen()]

    def is_watched(self, value: object) -> bool:
        """Whether ``value`` is a module or variable that existed before the trace."""
        return id(value) in self._watched

    def position(self, variable: nnx.Variable[Any]) -> int | None:
        """Index of a variable that this trace watches."""
        return self._positions.get(id(variable))

    def restore(self) -> None:
        for module, _ in self._modules:
            module.restore()
        for variable, _ in self._variables:
            variable.restore()
        for container in self._containers.values():
            container.restore()
        for saved in self._saved_linen():
            saved.restore()
        self.linen_variables.restore()
        # The trace ends here. Nothing may hold its arrays then.
        self._inputs.clear()
        self._counters.clear()
        self._initial_counters.clear()

    def assigned_arrays(self) -> tuple[list[Any], list[Any]]:
        """Return the arrays that replaced others, and the others if the trace has them.

        ``assignments`` describes them in the same order, those of the counters of random
        streams last.
        """
        found: list[tuple[Assignment, Any, Any]] = []
        for container in self._containers.values():
            if not container.is_changed:
                continue
            if container.is_replaced:
                container.reset()  # It is not a part of the model any more.
            elif not isinstance(container.owner, nnx.Intermediate):
                arrays = container.new_arrays()
                if arrays is None:
                    raise changed_structure(container.location)
                for key, *array in arrays:
                    location = container.location.inside((DictKey(key),))
                    found.append(
                        self._assignment(
                            container.container, key, location, None, *array
                        )
                    )
        for index, (saved, names) in enumerate(self._variables):
            variable = saved.variable
            if isinstance(variable, nnx.Intermediate):
                continue
            counter = index if isinstance(variable, nnx.RngCount) else None
            found += self._compared(
                variable,
                None,
                Location(names, variable),
                saved.value,
                variable.get_raw_value(),
                counter=counter,
            )
        for module, names in self._modules:
            before, after = module.attributes, module.current_attributes
            for name in {**before, **after}:
                if isinstance(after.get(name), nnx.Intermediate):
                    continue  # Recorded with sow or perturb, for inspection only.
                if is_length(module.module, name):
                    if before[name] != after[name]:
                        raise changed_structure(Location(names, module.module))
                    continue
                found += self._compared(
                    module.module,
                    name,
                    Location(names, module.module, (name,)),
                    before.get(name, _REMOVED),
                    after.get(name, _REMOVED),
                )
        found += self._assigned_linen_variables()
        found.sort(key=lambda assigned: assigned[0].random_count is not None)
        separated = self._separated_containers()
        self.assignments = [
            (
                replace(assignment, place=None)
                if assignment.place is not None and assignment.place.holder in separated
                else assignment
            )
            for assignment, _, _ in found
        ]
        olds = [
            old
            for assignment, (_, old, _) in zip(self.assignments, found)
            if assignment.place is not None and isinstance(old, Tracer)
        ]
        return [new for _, _, new in found], olds

    def _separated_containers(self) -> set[int]:
        """The numbers of dictionaries and lists that are not shared as before the call.

        For example, two attributes hold the same dictionary, and ``nnx.jit`` gives each
        of them its own one. The next call then computes something else.
        """
        pairs: set[tuple[int, int]] = set()

        def compare(old: object, new: object) -> None:
            parts: Iterable[tuple[object, object]] = ()
            if isinstance(old, tuple) and isinstance(new, tuple):
                parts = zip(old, new)
            elif id(old) in self._containers and isinstance(new, (dict, list)):
                if (id(old), id(new)) in pairs:
                    return
                pairs.add((id(old), id(new)))
                before, after = self._containers[id(old)].entries, entries_of(new)
                parts = [(before[key], after[key]) for key in before if key in after]
            for part in parts:
                compare(*part)

        for variable, _ in self._variables:
            compare(variable.value, variable.variable.get_raw_value())
        for module, _ in self._modules:
            attributes = module.current_attributes
            for name, value in module.attributes.items():
                compare(value, attributes.get(name))
        before = Counter(old for old, _ in pairs)
        after = Counter(new for _, new in pairs)
        return {
            self._numbers[old]
            for old, new in pairs
            if before[old] > 1 or after[new] > 1
        }

    def present_arrays(self) -> dict[Place, tuple[str, Any]]:
        """All arrays and numbers in the watched objects, with their names."""
        found: list[_Content] = []
        for saved, names in self._variables:
            variable = saved.variable
            number = self._numbers[id(variable)]
            value = variable.get_raw_value()
            found.append((number, None, Location(names, variable), value))
        for module, names in self._modules:
            number = self._numbers[id(module.module)]
            for name, value in module.current_attributes.items():
                location = Location(names, module.module, (name,))
                found.append((number, name, location, value))
        for variables in self.linen_variables.contents():
            found += self._linen_contents(variables, variables.entries)
        return _arrays_by_place(found)

    def arrays_of_setup(self) -> dict[Place, tuple[str, Any]]:
        """The arrays that ``setup`` of Flax Linen modules wrote before the first call."""
        return _arrays_by_place(
            content
            for variables in self.linen_variables.saved
            for content in self._linen_contents(variables, variables.set_up)
        )

    def _linen_contents(
        self, variables: SavedDictionary, entries: Mapping[str, Any]
    ) -> list[_Content]:
        place = self._linen_locations.get(id(variables.dictionary))
        if place is None:
            return []
        number = self._numbers[id(variables.dictionary)]
        return [
            (number, name, place.inside((DictKey(name),)), value)
            for name, value in entries.items()
            if not isinstance(value, dict)
        ]

    def _linen_location(self, saved: SavedDictionary, path: _Path) -> LinenLocation:
        """The name of the variables in a dictionary, also in one that is new."""
        location = self._linen_locations.get(id(saved.dictionary))
        if location is not None:
            return location
        models = [
            LinenLocation(names, module, path)
            for names, module in self._linen_models[saved.scope.root]
        ]
        around = [
            model
            for model in models
            if path[: len(model.module.scope.path)] == tuple(model.module.scope.path)
        ]
        return (*around, *models)[0]

    def _assigned_linen_variables(self) -> Iterator[tuple[Assignment, Any, Any]]:
        for saved in self.linen_variables.contents():
            if saved.path is None or saved.collection in _RECORDED:
                continue
            dictionary = saved.dictionary
            before = self.linen_variables.before(dictionary)
            place = self._linen_location(saved, saved.path)
            for name, new in saved.entries.items():
                old = before.get(name, _REMOVED)
                if isinstance(new, dict) or (
                    old is _REMOVED and not _holds_tracers(new)
                ):
                    continue
                location = place.inside((DictKey(name),))
                yield from self._compared(dictionary, name, location, old, new)

    def _compared(
        self,
        owner: object,
        key: Hashable,
        location: Location | LinenLocation,
        old: Any,
        new: Any,
        *,
        counter: int | None = None,
    ) -> list[tuple[Assignment, Any, Any]]:
        """The new arrays under ``key``; report any other change."""
        if old is new:
            return []
        arrays = _new_arrays(old, new)
        if arrays is None:
            is_replaced = isinstance(old, nnx.Variable) and isinstance(
                new, nnx.Variable
            )
            choice = _WRITE_CHOICE if is_replaced else ONCE_CHOICE
            raise changed_structure(location, choice)
        return [
            self._assignment(owner, key, location, counter, *array) for array in arrays
        ]

    def _assignment(
        self,
        owner: object,
        key: Hashable,
        location: Location | LinenLocation,
        counter: int | None,
        path: _Path,
        old: Any,
        new: Any,
    ) -> tuple[Assignment, Any, Any]:
        is_new = old is None or old is _REMOVED
        assignment = Assignment(
            location.inside(path),
            None if is_new else self._place(owner, key, path),
            None if isinstance(old, Tracer) else old,
            counter,
        )
        return assignment, old, new


def _full_name(
    names: SourceNames, owner: nnx.Variable[Any] | nnx.Pytree, attribute: str = ""
) -> str:
    """The path of a variable, or of an attribute of a module."""
    # The attributes of ``nnx.List`` have numbers as names.
    parts = [names.path(owner), str(attribute)]
    return ".".join(part for part in parts if part) or "state"


def _module_around(
    value: nnx.Variable[Any] | nnx.Pytree, names: SourceNames
) -> tuple[nnx.Module | None, str]:
    """The innermost module that holds ``value``, and its path."""
    exported = active_source_names()
    if exported is not None and exported.path(value) is not None:
        names = exported
    modules = {
        names.path(module) or "": module
        for module in names.objects
        if isinstance(module, nnx.Module)
    }
    parts = (names.path(value) or "").split(".")
    for length in range(len(parts), -1, -1):
        location = ".".join(parts[:length])
        if location in modules:
            return modules[location], location
    return None, ""


def _owner_of(value: nnx.Variable[Any] | nnx.Pytree, names: SourceNames) -> str:
    """Describe the innermost module that holds ``value``."""
    module, location = _module_around(value, names)
    if module is None:
        return "The function"
    kind = type(module)
    library = kind.__module__.startswith("flax.nnx")
    name = f"nnx.{kind.__name__}" if library else kind.__name__
    return f"{name} at '{location}'" if location else name


_CHANGES: ContextVar[StateChanges | None] = ContextVar(
    "jax2onnx_module_state_changes", default=None
)


class _UnknownModuleError(UnfaithfulExportError):
    """The function changes a module that its trace does not watch."""


def interrupt_setup(
    method: Callable[..., Any], args: Any, kwargs: Any, context: Any
) -> Any:
    """Continue a call of a Flax Linen method, maybe in another trace."""
    changes = _CHANGES.get()
    call = functools.partial(method, *args, **kwargs)
    if changes is None or context.method_name != "setup":
        return call()
    return changes.set_up(context.module, call)


@contextmanager
def watch_module_state(
    *callables: SourceNames | None,
    outside: object = None,
    inputs: Mapping[Place, Any] | None = None,
) -> Iterator[StateChanges]:
    """Take the modules of ``callables`` into the current trace.

    ``outside`` is the trace that was running before. ``inputs`` are arrays of the current
    trace that replace arrays of the modules.
    """
    changes = StateChanges(_CHANGES.get(), outside, inputs)
    token = _CHANGES.set(changes)
    try:
        for names in callables:
            if names is not None:
                changes.watch(names)
                changes.watch_linen(names)
        yield changes
    except (TraceContextError, ValueError) as error:
        if isinstance(error, TraceContextError) or "different trace level" in str(
            error
        ):
            raise _UnknownModuleError(
                "A Flax NNX module that the exported function does not own",
                "Flax lets it change its variables only where it was created, which "
                "is outside of the exported function.",
                [_CLONE_CHOICE, FUNCTIONAL_CHOICE],
            ) from error
        raise
    finally:
        _CHANGES.reset(token)
        changes.restore()


def watch_callable(function: Callable[..., Any]) -> None:
    """Include modules that were created during the export, such as declared state."""
    changes = _CHANGES.get()
    if changes is not None:
        changes.watch(SourceNames(function))


def watch_argument(value: Any) -> None:
    """Include the modules in an argument of the exported callable."""
    changes = _CHANGES.get()
    if changes is not None:
        changes.watch(SourceNames(value))


def is_watched(value: object) -> bool:
    """Whether the current trace compares the state of ``value``."""
    changes = _CHANGES.get()
    return changes is not None and changes.is_watched(value)


@dataclass(frozen=True)
class _Place:
    """Stands for a result of a call in the new content of an object."""

    index: int


@dataclass(frozen=True)
class _NewContent:
    """A new value of a variable, attribute of a module, or content of a container."""

    target: SavedVariable | SavedModule | SavedContainer
    attribute: Any  # its name, or the keys of a dictionary
    value: Any  # with places instead of arrays; `_REMOVED` for a deleted attribute


@dataclass(frozen=True)
class _NewVariable:
    """A variable that a call created, for example to record a value with sow."""

    variable: nnx.Variable[Any]
    value: Any


class CallState(CallStateProtocol):
    """What an ``@onnx_function`` call changed in the modules that it can reach.

    The body of the function is traced on its own. In JAX, a call can also write
    to its modules, for example the running statistics of a normalization. Such
    a new array becomes one more result of the function, and the surrounding
    trace then assigns it, as if the function had run there.
    """

    def __init__(
        self,
        changes: StateChanges,
        surrounding: StateChanges | None,
        linen_path: tuple[str, ...],
    ) -> None:
        self._changes = changes
        self._surrounding = surrounding
        self._linen_path = linen_path  # of the function in a Flax Linen model
        self._contents: list[_NewContent] = []
        self._arrays: list[Any] = []
        self._old: list[Any] = []  # the replaced content for each new array
        self._names: list[str] = []
        self._counter: list[int | None] = []
        self._values: list[Any] = []
        self._linen: list[tuple[SavedLinenModule | SavedLinenScope, Any]] = []
        self._linen_variables: list[tuple[SavedDictionary, dict[str, Any]]] = []

    def collect(self, flags: Sequence[Any]) -> list[Any]:
        """Find the new contents after the call, and return their arrays.

        ``flags`` are flags of the model in this trace. A module cannot store one: the
        program around the call would read the value that the flag has now, and the
        user of the model can choose the other one.
        """
        changes = self._changes
        self._linen = changes.linen_contents()
        for index, (saved, names) in enumerate(changes._variables):
            variable = saved.variable
            new = variable.get_raw_value()
            counter = index if isinstance(variable, nnx.RngCount) else None
            old = saved.value
            if new is old or id(new) in changes._initial_counters:
                continue
            name = _full_name(names, variable)
            value = self._split(old, new, name, counter, flags)
            if value is None:
                raise changed_structure(Location(names, variable))
            self._contents.append(_NewContent(saved, "", value))
        for module, names in changes._modules:
            before, after = module.attributes, module.current_attributes
            for name in {**before, **after}:
                new = after.get(name, _REMOVED)
                if new is before.get(name, _REMOVED):
                    continue
                full_name = _full_name(names, module.module, name)
                value = self._split(before.get(name), new, full_name, None, flags)
                if value is None:
                    raise changed_structure(Location(names, module.module, (name,)))
                self._contents.append(_NewContent(module, name, value))
            if module.new_kinds is not None:
                content = _NewContent(module, module.KINDS, module.new_kinds)
                self._contents.append(content)
        for container in changes._containers.values():
            if not container.is_changed:
                continue
            old_entries, entries = container.entries, container.contents()
            names = container.location.names
            name = _full_name(names, container.owner, container.attribute)
            value = self._split(
                [*old_entries.values()], [*entries.values()], name, None, flags
            )
            if value is None:
                raise changed_structure(container.location)
            self._contents.append(_NewContent(container, tuple(entries), value))
        self._collect_linen_variables(flags)
        # The trace ends after this. Nothing may hold its arrays then.
        arrays, self._arrays = self._arrays, []
        return arrays

    def _collect_linen_variables(self, flags: Sequence[Any]) -> None:
        """Find the new values of Flax Linen variables, also of those that are new."""
        variables = self._changes.linen_variables
        for saved in variables.contents():
            contents: dict[str, Any] = {}
            if saved.path is not None:
                before = variables.before(saved.dictionary)
                place = saved.path[_common_length(saved.path, self._linen_path) :]
                for name, value in saved.entries.items():
                    old = before.get(name)
                    if value is old or isinstance(value, dict):
                        continue
                    if not _holds_tracers(value):
                        continue
                    full_name = ".".join((*place, str(name)))
                    content = self._split(old, value, full_name, None, flags)
                    if content is None:
                        raise NotImplementedError(
                            f"The Flax Linen variable '{full_name}' holds a new object "
                            "of Flax NNX. An ONNX function cannot return it."
                        )
                    contents[name] = content
            saved.entries.update(contents)
            saved.write()
            self._linen_variables.append((saved, contents))

    def _split(
        self, old: Any, new: Any, name: str, counter: int | None, flags: Sequence[Any]
    ) -> Any | None:
        """Take the arrays out of a new content; None if it holds another object."""
        is_part = self._changes.is_part
        kept = {id(leaf) for leaf in jax.tree.leaves(old, is_leaf=is_part)}
        leaves, treedef = jax.tree.flatten(new, is_leaf=is_part)
        places = []
        for leaf in leaves:
            if id(leaf) in kept or not isinstance(leaf, (jax.Array, np.ndarray)):
                if self._changes.is_watched(leaf) or not _is_object(leaf):
                    places.append(leaf)
                elif isinstance(leaf, nnx.Variable):
                    content = self._split(None, leaf.get_raw_value(), name, None, flags)
                    SavedVariable(leaf).set_value(content)
                    places.append(_NewVariable(leaf, content))
                else:
                    return None
                continue
            if any(leaf is flag for flag in flags):
                raise ValueError("A module stores a flag of the model")
            places.append(_Place(len(self._arrays)))
            self._arrays.append(leaf)
            self._old.append(old if treedef.num_leaves == 1 else None)
            self._names.append(name)
            self._counter.append(counter)
        return keep_order(new, jax.tree.unflatten(treedef, places))

    def select(
        self, closed: ClosedJaxpr, operands: Sequence[Any]
    ) -> tuple[ClosedJaxpr, list[str]]:
        """Keep only the new arrays that the function has to return, and name them."""
        count = len(self._names)
        outputs = closed.jaxpr.outvars
        returned = outputs[: len(outputs) - count]
        assigned = outputs[len(outputs) - count :]
        order = sorted(range(count), key=lambda i: self._counter[i] is not None)
        others = sum(counter is None for counter in self._counter)
        ordered = closed.replace(
            jaxpr=closed.jaxpr.replace(
                outvars=[*returned, *(assigned[index] for index in order)]
            )
        )
        used = used_counters(ordered.jaxpr, len(returned) + others)
        self._report_counters(used | self._changes.counts_in_calls)
        closed = without_marks(ordered)

        jaxpr = closed.jaxpr
        returned = jaxpr.outvars[: len(returned)]
        sources = [forwarded_atom(jaxpr, atom) for atom in returned]
        self._values = [None] * count
        kept: list[Any] = []
        names: list[str] = []
        for index, atom in zip(order, jaxpr.outvars[len(returned) :]):
            source = forwarded_atom(jaxpr, atom)
            position = atom_position(jaxpr.invars, source)
            is_constant, value = constant_atom(closed, source)
            if self._counter[index] is not None and not is_constant:
                is_constant, value = computed_constant(closed, source)
            if position is not None:
                self._values[index] = operands[position]
            elif is_constant:
                old = self._old[index]
                unchanged = same_constant(self._changes._counter_value(old), value)
                self._values[index] = old if unchanged else value
            elif (place := atom_position(sources, source)) is not None:
                self._values[index] = _Place(place)  # The function returns it anyway.
            else:
                self._values[index] = _Place(len(returned) + len(kept))
                kept.append(atom)
                names.append(self._names[index])
        return closed.replace(jaxpr=jaxpr.replace(outvars=[*returned, *kept])), names

    def _report_counters(self, used: set[int]) -> None:
        if self._surrounding is not None:
            for index in used:
                variable = self._changes._variables[index][0].variable
                position = self._surrounding.position(variable)
                if position is not None:
                    self._surrounding.counts_in_calls.add(position)

    def _filled(self, content: Any, values: Sequence[Any]) -> Any:
        """Return ``content`` with the ``values`` in their places."""

        def fill(leaf: Any) -> Any:
            if isinstance(leaf, _Place):
                return values[leaf.index]
            if isinstance(leaf, _NewVariable):
                created = SavedVariable(leaf.variable)
                created.set_level(current_trace_level())
                created.set_value(self._filled(leaf.value, values))
                return leaf.variable
            return leaf

        is_part = self._changes.is_part
        return keep_order(content, jax.tree.map(fill, content, is_leaf=is_part))

    def assign(self, arrays: Sequence[Any]) -> None:
        """Write the new contents; ``arrays`` are all results of the function."""
        values = [
            arrays[value.index] if isinstance(value, _Place) else value
            for value in self._values
        ]
        for content in self._contents:
            target = content.target
            if isinstance(target, SavedContainer):
                filled = self._filled(content.value, values)
                target.assign(dict(zip(content.attribute, filled)))
                continue
            if isinstance(target, SavedModule):
                if content.value is _REMOVED:
                    target.remove(content.attribute)
                    continue
                value = self._filled(content.value, values)
                if value is not target.attributes.get(content.attribute, _REMOVED):
                    target.assign(content.attribute, value)
                continue
            value = self._filled(content.value, values)
            if value is not target.value:
                target.assign(self._marked(target.variable, value))
        for saved, contents in self._linen:
            saved.assign(contents)
        # Flax uses the copy of a module again as long as it exists.
        self._linen.clear()
        for variables, new in self._linen_variables:
            for name, content in new.items():
                variables.entries[name] = self._filled(content, values)
            variables.write()

    @contextmanager
    def after_call(self) -> Iterator[None]:
        """Let Flax Linen modules hold the arrays that their ``setup`` computed."""
        for saved, contents in self._linen:
            saved.assign(contents)
        try:
            yield
        finally:
            for saved, _ in self._linen:
                saved.restore()

    def _marked(self, variable: nnx.Variable[Any], value: Any) -> Any:
        """Let the surrounding trace notice the use of a counter's new value."""
        surrounding = self._surrounding
        if (
            surrounding is None
            or not isinstance(variable, nnx.RngCount)
            or isinstance(value, Tracer)
        ):
            return value
        position = surrounding.position(variable)
        return value if position is None else surrounding._mark_counter(value, position)


def trace_call_state(
    function: Callable[..., Any],
    objects: Callable[..., Any],
    *specs: Any,
    flags: int = 0,
) -> tuple[ClosedJaxpr, CallState]:
    """Trace a call of a function that can reach the modules in ``objects``.

    The arrays that the call assigned to modules follow its results. The last ``flags``
    arguments are flags of the model.
    """
    reachable = SourceNames(objects)
    try:
        return _trace_call(function, [reachable], *specs, flags=flags)
    except _UnknownModuleError:
        # A method can also use another module of the model, such as a global one.
        modules = [active_source_names(), reachable]
        return _trace_call(function, modules, *specs, flags=flags)


def _common_length(first: Sequence[str], second: Sequence[str]) -> int:
    """How many parts at the beginning of two paths are equal."""
    pairs = zip(first, second)
    return sum(1 for _ in itertools.takewhile(lambda pair: pair[0] == pair[1], pairs))


def _linen_path(names: SourceNames) -> tuple[str, ...]:
    """The innermost place in a Flax Linen model with all modules of a function."""
    paths: list[tuple[str, ...]] = [
        module.scope.path
        for module in names.objects
        if isinstance(module, linen.Module) and module.scope is not None
    ]
    if not paths:
        return ()
    first, *others = paths
    return first[: min([len(first), *(_common_length(first, path) for path in others)])]


def _trace_call(
    function: Callable[..., Any],
    modules: Sequence[SourceNames | None],
    *specs: Any,
    flags: int,
) -> tuple[ClosedJaxpr, CallState]:
    states: list[CallState] = []
    outside = current_trace()
    path = () if modules[-1] is None else _linen_path(modules[-1])

    def traced(*values: Any) -> tuple[Any, Sequence[Any]]:
        surrounding = _CHANGES.get()
        with watch_module_state(*modules, outside=outside) as changes:
            state = CallState(changes, surrounding, path)
            result = function(*values)
            states[:] = [state]
            return result, state.collect(values[len(values) - flags :])

    name_in_errors(traced, function)
    return make_call_jaxpr(traced, *specs), states[0]
