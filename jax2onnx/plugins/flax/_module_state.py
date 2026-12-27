# jax2onnx/plugins/flax/_module_state.py

"""Trace Flax NNX modules that write to their own variables.

NNX modules are Python objects with state. Transforms such as ``nnx.jit``,
``nnx.remat`` and ``nnx.scan`` write every variable of a module back after the
call, changed or not, and Flax allows this only at the trace level that created
the module. The export therefore takes the modules of the exported callable into
its trace. It compares their state after the call, reports a value that the
exported model would lose, and restores the modules.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import functools
import itertools
import operator
from typing import Any, Final

from flax import linen, nnx
from flax.errors import TraceContextError
import jax
from jax.tree_util import tree_flatten_with_path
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
    running_modules,
)
from jax2onnx._compat.jax import (
    ClosedJaxpr,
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
from jax2onnx.converter.pytree_io import keep_order
from jax2onnx.converter.source_names import SourceNames, active_source_names
from jax2onnx.plugins._announcements import Change, announce
from jax2onnx.plugins._function_calls import computed_from_inputs
from jax2onnx.plugins._module_state import CallState as CallStateProtocol
from jax2onnx.plugins._module_state import make_call_jaxpr, name_in_errors
from jax2onnx.plugins.jax.random._prng_mode import (
    random_choices,
    threefry_enabled,
)

_INFERENCE_CHOICE: Final[str] = (
    "export inference behavior: call model.eval() before the export"
)
_FUNCTIONAL_CHOICE: Final[str] = (
    "make the changing state an input and an output of the model with nnx.split "
    "and nnx.merge, as shown in https://enpasos.github.io/jax2onnx/user_guide/"
    "faithful_inference/#state-that-changes"
)
_CLONE_CHOICE: Final[str] = (
    "export the module itself, or use a copy of it inside the exported function: "
    "nnx.clone(module)"
)


# Marks the counter of a random stream in a trace, to find out whether a result
# depends on it. The marks are removed before the trace is converted.
_RANDOM_COUNT: Final[Primitive] = Primitive("nnx.random_count")
_RANDOM_COUNT.def_abstract_eval(lambda count, *, index: count)
_RANDOM_COUNT.def_impl(lambda count, *, index: count)


# A dictionary with more entries is a table, such as the words that a model knows.
_MAX_ENTRIES: Final[int] = 10_000


@dataclass(frozen=True)
class _Assignment:
    """A new value of a variable or attribute; arrays are compared after the trace."""

    explain: Callable[[], UnfaithfulExportError] | None
    old: Any
    random_count: int | None = None


def _report(explain: Callable[[], UnfaithfulExportError] | None) -> None:
    """Report a lost change. Until version 1.0, one inside a container is announced."""
    if explain is None:
        announce(Change.CONTAINER)
    else:
        raise explain()


def _without_marks(closed: ClosedJaxpr, results: int) -> tuple[ClosedJaxpr, set[int]]:
    """Remove the marks; return those that the first ``results`` results use."""
    jaxpr = closed.jaxpr
    sources = {
        id(eqn.outvars[0]): eqn.invars[0]
        for eqn in jaxpr.eqns
        if eqn.primitive is _RANDOM_COUNT
    }
    if not sources:
        return closed, set()
    used = {
        eqn.params["index"]
        for eqn in live_equations(jaxpr, results)
        if eqn.primitive is _RANDOM_COUNT
    }

    def unmarked(atoms: Sequence[Any]) -> list[Any]:
        return [sources.get(id(atom), atom) for atom in atoms]

    equations = [
        eqn.replace(invars=unmarked(eqn.invars))
        for eqn in jaxpr.eqns
        if eqn.primitive is not _RANDOM_COUNT
    ]
    outputs = unmarked(jaxpr.outvars)
    read = {id(atom) for eqn in equations for atom in eqn.invars}
    read.update(id(atom) for atom in outputs)
    constants = [
        (var, value)
        for var, value in zip(jaxpr.constvars, closed.consts)
        if id(var) in read
    ]
    jaxpr = jaxpr.replace(
        eqns=equations, outvars=outputs, constvars=[var for var, _ in constants]
    )
    return ClosedJaxpr(jaxpr, [value for _, value in constants]), used


_REMOVED: Final[object] = object()  # An attribute or entry that does not exist.


def _is_object(value: object) -> bool:
    return isinstance(value, (nnx.Variable, nnx.Pytree))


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


def _new_arrays(old: object, new: object) -> list[tuple[Any, Any]] | None:
    """Pairs of replaced arrays; ``None`` if ``new`` differs in another way.

    An array in a new entry of a dictionary or list replaces ``None``.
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
    replaced: list[tuple[Any, Any]] = []
    for path, after in new_leaves:
        before = partners.get(path)
        if before is after:
            continue
        if isinstance(after, (jax.Array, np.ndarray)):
            replaced.append((before, after))
        elif _is_object(before) or _is_object(after) or not _equal(before, after):
            return None
    return replaced


def _arrays(value: object) -> list[Any]:
    """The arrays in a new entry of a dictionary or list."""
    if _holds_itself(value):
        return []
    leaves = jax.tree.leaves(value, is_leaf=_is_object)
    return [leaf for leaf in leaves if isinstance(leaf, (jax.Array, np.ndarray))]


def _same_constant(first: Any, second: Any) -> bool:
    if first is second:
        return True
    if not isinstance(first, (jax.Array, np.ndarray)) or isinstance(first, Tracer):
        return False
    if first.shape != second.shape or first.dtype != second.dtype:
        return False
    if jax.dtypes.issubdtype(first.dtype, jax.dtypes.prng_key):
        first, second = jax.random.key_data(first), jax.random.key_data(second)
    return bool(np.array_equal(np.asarray(first), np.asarray(second)))


def _holds_tracers(value: object) -> bool:
    leaves = jax.tree.leaves(value, is_leaf=_is_object)
    return any(isinstance(leaf, Tracer) or _is_object(leaf) for leaf in leaves)


def _number_of_draws(counters: dict[Any, Any]) -> int:
    """How often the scopes of Flax Linen have drawn random numbers."""
    return sum(
        _number_of_draws(value) if isinstance(value, dict) else value
        for value in counters.values()
    )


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


class SavedContainer:
    """A dictionary or list in a variable or module, with the content that it has now.

    A program can change it in place. It stays the same object, because others hold it.
    """

    def __init__(
        self,
        container: dict[Any, Any] | list[Any],
        owner: nnx.Variable[Any] | nnx.Pytree,
        attribute: str,
        names: SourceNames,
    ) -> None:
        self.container = container
        self.owner = owner
        self.attribute = attribute
        self.names = names
        self.entries = self.contents()

    def contents(self) -> dict[Any, Any]:
        """The entries that it has at the moment, those of a list by their positions.

        The methods of a subclass are not used, because they can have side effects.
        """
        if isinstance(self.container, dict):
            return dict(dict.items(self.container))
        return dict(enumerate(list.__iter__(self.container)))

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

    def new_arrays(self) -> list[tuple[Any, Any]] | None:
        """Pairs of replaced arrays; ``None`` if other old content has changed.

        An array in a new or empty entry replaces ``_REMOVED``.
        """
        entries = self.contents()
        if not self.entries.keys() <= entries.keys():
            return None
        replaced: list[tuple[Any, Any]] = []
        for key, after in entries.items():
            before = self.entries.get(key)
            if before is after:
                continue
            if before is None:
                replaced += [(_REMOVED, array) for array in _arrays(after)]
            elif (pairs := _new_arrays(before, after)) is None:
                return None
            else:
                replaced += pairs
        return replaced

    def assign(self, entries: dict[Any, Any]) -> None:
        self.container.clear()
        if isinstance(self.container, dict):
            self.container.update(entries)
        else:
            self.container.extend(entries.values())

    def restore(self) -> None:
        if self.is_changed:
            self.assign(self.entries)


class StateChanges:
    """Compare the modules of a callable before and after one trace of it."""

    def __init__(
        self, surrounding: StateChanges | None = None, outside: object = None
    ) -> None:
        self._surrounding = surrounding
        self._outside = outside  # The trace that continues after this one.
        self._level = current_trace_level()
        self._variables: list[tuple[SavedVariable, SourceNames]] = []
        self._positions: dict[int, int] = {}
        self._modules: list[tuple[SavedModule, SourceNames]] = []
        self._containers: dict[int, SavedContainer] = {}
        # The bound Flax Linen modules that existed before the trace, and their scopes.
        self._linen: dict[int, SavedLinenModule] = {}
        self._linen_scopes: dict[int, SavedLinenScope] = {}
        self.linen_variables = SavedLinenVariables()
        self._linen_keys: set[int] = set()
        self._linen_without_setup: list[SavedLinenModule] = []
        self._assignments: list[_Assignment] = []
        self._watched: set[int] = set()
        # The marked counters of random streams, and their values.
        self._counters: dict[int, tuple[Any, Any]] = {}
        self._initial_counters: set[int] = set()
        self._counts_in_calls: set[int] = set()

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
        """Take the modules of a callable into the current trace."""
        for value in names.objects:
            if id(value) in self._watched:
                continue
            self._watched.add(id(value))
            saved: SavedVariable | SavedModule
            if isinstance(value, nnx.Variable):
                saved = SavedVariable(value)
                self._watch_containers(saved.value, value, "", names)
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
                    self._watch_containers(attribute, value, name, names)
                self._modules.append((saved, names))
            else:
                continue
            saved.set_level(self._level)

    def _watch_containers(
        self,
        value: object,
        owner: nnx.Variable[Any] | nnx.Pytree,
        attribute: str,
        names: SourceNames,
    ) -> None:
        """Remember the content of the dictionaries and lists in ``value``."""
        parts: Sequence[object] = ()
        if isinstance(value, tuple):
            parts = value
        elif isinstance(value, (dict, list)) and len(value) <= _MAX_ENTRIES:
            if id(value) not in self._containers:
                saved = SavedContainer(value, owner, attribute, names)
                self._containers[id(value)] = saved
                parts = [*saved.entries.values()]
        for part in parts:
            self._watch_containers(part, owner, attribute, names)

    def is_part(self, value: object) -> bool:
        """Whether ``value`` stays the same object when its content changes."""
        return _is_object(value) or id(value) in self._containers

    def watch_linen(self, names: SourceNames) -> None:
        """Remember the Flax Linen modules that existed before the trace."""
        for module in (*names.objects, *running_modules()):
            if not isinstance(module, linen.Module) or module.scope is None:
                continue
            root = module.scope.root
            if id(module) not in self._linen:
                self._linen[id(module)] = SavedLinenModule(module)
            if id(root) not in self._linen_scopes:
                self._linen_scopes[id(root)] = SavedLinenScope(root)
            self.linen_variables.add(module.scope)
            self._linen_keys.update(id(key.rng) for key in module.scope.rngs.values())

    @property
    def watches_linen(self) -> bool:
        return bool(self._linen)

    def _saved_linen(self) -> Iterator[SavedLinenModule | SavedLinenScope]:
        yield from self._linen.values()
        yield from self._linen_scopes.values()

    def _kept(self, module: linen.Module) -> linen.Module | None:
        """The module that holds ``module`` and that can be used after the trace, too.

        It existed before, or it is the copy of a module that the program passes to
        several others.
        """
        is_known = id(module.scope.root) in self._linen_scopes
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
            draws = _number_of_draws(module.scope.root.rng_counters)
            result = setup()
            if draws == _number_of_draws(module.scope.root.rng_counters):
                self._linen_without_setup.append(saved)
            return result
        if id(module) not in self._linen and (
            id(kept) in self._linen or self._linen_scopes[id(kept.scope.root)].had(kept)
        ):
            self._linen[id(module)] = SavedLinenModule(module, runs_setup=True)
        token = _CHANGES.set(self._surrounding)
        try:
            with in_trace(self._outside):
                if self._surrounding is None:
                    return setup()
                return self._surrounding.set_up(module, setup)
        finally:
            _CHANGES.reset(token)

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
        self._counters.clear()  # They belong to the trace, which ends here.
        self._initial_counters.clear()

    def assigned_arrays(self) -> list[Any]:
        """Return every array that replaced another one, as results of the trace."""
        self._assignments = []
        arrays: list[Any] = []
        for container in self._containers.values():
            if not container.is_changed:
                continue
            if container.is_replaced:
                container.restore()  # It is not a part of the model any more.
            elif not isinstance(container.owner, nnx.Intermediate):
                arrays += self._register(None, container.new_arrays())
        for index, (saved, names) in enumerate(self._variables):
            variable = saved.variable
            if isinstance(variable, nnx.Intermediate):
                continue
            arrays += self._compare(
                functools.partial(self._explain_variable, variable, names),
                saved.value,
                variable.get_raw_value(),
                random_count=index if isinstance(variable, nnx.RngCount) else None,
            )
        for module, names in self._modules:
            before, after = module.attributes, module.current_attributes
            for name in {**before, **after}:
                if isinstance(after.get(name), nnx.Intermediate):
                    continue  # Recorded with sow or perturb, for inspection only.
                arrays += self._compare(
                    functools.partial(
                        self._explain_attribute, module.module, name, names
                    ),
                    before.get(name, self),
                    after.get(name, self),
                )
        return arrays

    def _compare(
        self,
        explain: Callable[[], UnfaithfulExportError],
        old: object,
        new: object,
        random_count: int | None = None,
    ) -> list[Any]:
        if old is new:
            return []
        return self._register(explain, _new_arrays(old, new), random_count)

    def _register(
        self,
        explain: Callable[[], UnfaithfulExportError] | None,
        replaced: list[tuple[Any, Any]] | None,
        random_count: int | None = None,
    ) -> list[Any]:
        if replaced is None:
            _report(explain)
            return []
        self._assignments += [
            _Assignment(explain, before, random_count) for before, _ in replaced
        ]
        return [after for _, after in replaced]

    def checked_results(self, closed: ClosedJaxpr) -> ClosedJaxpr:
        """Return ``closed`` without the assigned arrays, which end its results.

        Raise an error if a new value would be lost: one that is neither the old
        value, nor an input, nor one of the results. The next random numbers of the
        model matter only if a result depends on them.
        """
        count = len(closed.jaxpr.outvars) - len(self._assignments)
        closed, random_counts = _without_marks(closed, count)
        random_counts |= self._counts_in_calls
        if not threefry_enabled():
            random_counts.clear()  # The random operators of ONNX ignore the key.
        if not self._assignments:
            return closed
        jaxpr = closed.jaxpr
        results = [forwarded_atom(jaxpr, atom) for atom in jaxpr.outvars[:count]]
        computed: set[int] | None = None
        for assignment, atom in zip(self._assignments, jaxpr.outvars[count:]):
            if not random_counts.issuperset({assignment.random_count} - {None}):
                continue
            source = forwarded_atom(jaxpr, atom)
            if any(source is kept for kept in (*jaxpr.invars, *results)):
                continue
            if assignment.old is _REMOVED:
                # A program can store what it needs again, such as a table of positions.
                if computed is None:
                    computed = computed_from_inputs(jaxpr)
                if id(source) not in computed:
                    continue
            is_constant, value = constant_atom(closed, source)
            if not is_constant or not _same_constant(assignment.old, value):
                _report(assignment.explain)
        return closed.replace(jaxpr=jaxpr.replace(outvars=jaxpr.outvars[:count]))

    def _explain_variable(
        self, variable: nnx.Variable[Any], names: SourceNames
    ) -> UnfaithfulExportError:
        return _lost_variable(_owner_of(variable, names), variable)

    def _explain_container(self, saved: SavedContainer) -> UnfaithfulExportError:
        if isinstance(saved.owner, nnx.Variable):
            return self._explain_variable(saved.owner, saved.names)
        return self._explain_attribute(saved.owner, saved.attribute, saved.names)

    def _explain_attribute(
        self, module: nnx.Pytree, attribute: str, names: SourceNames
    ) -> UnfaithfulExportError:
        return UnfaithfulExportError(
            _owner_of(module, names),
            f"it changes its attribute '{attribute}' while it runs. The exported "
            "model would lose that change.",
            [_FUNCTIONAL_CHOICE],
        )


def _full_name(
    names: SourceNames, owner: nnx.Variable[Any] | nnx.Pytree, attribute: str = ""
) -> str:
    """The path of a variable, or of an attribute of a module."""
    # The attributes of ``nnx.List`` have numbers as names.
    parts = [names.path(owner), str(attribute)]
    return ".".join(part for part in parts if part) or "state"


def _owner_of(value: nnx.Variable[Any] | nnx.Pytree, names: SourceNames) -> str:
    """Describe the innermost module that holds ``value``."""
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
            kind = type(modules[location])
            library = kind.__module__.startswith("flax.nnx")
            name = f"nnx.{kind.__name__}" if library else kind.__name__
            return f"{name} at '{location}'" if location else name
    return "The function"


def _lost_variable(
    operation: str, variable: nnx.Variable[Any]
) -> UnfaithfulExportError:
    if isinstance(variable, nnx.RngState):
        return UnfaithfulExportError(
            operation,
            "it draws new random numbers from the model's own stream on every call. "
            "The exported model would use the same random numbers each time.",
            random_choices(_INFERENCE_CHOICE, _FUNCTIONAL_CHOICE),
        )
    if isinstance(variable, nnx.BatchStat):
        return UnfaithfulExportError(
            f"{operation} in training mode",
            "it normalizes with the statistics of the current batch and updates the "
            "running statistics. The exported model would lose that update.",
            [
                f"{_INFERENCE_CHOICE}, or pass use_running_average=True",
                _FUNCTIONAL_CHOICE,
            ],
        )
    return UnfaithfulExportError(
        operation,
        f"it assigns a new value to a {type(variable).__name__} of the model while it "
        "runs. The exported model would lose that value.",
        [_FUNCTIONAL_CHOICE],
    )


_CHANGES: ContextVar[StateChanges | None] = ContextVar(
    "jax2onnx_module_state_changes", default=None
)


class _UnknownModuleError(UnfaithfulExportError):
    """The function changes a module that its trace does not watch."""


def _set_up(method: Callable[..., Any], args: Any, kwargs: Any, context: Any) -> Any:
    """Continue a call of a Flax Linen method, maybe in another trace."""
    changes = _CHANGES.get()
    call = functools.partial(method, *args, **kwargs)
    if changes is None or context.method_name != "setup":
        return call()
    return changes.set_up(context.module, call)


@contextmanager
def watch_module_state(
    *callables: SourceNames | None, outside: object = None
) -> Iterator[StateChanges]:
    """Take the modules of ``callables`` into the current trace.

    ``outside`` is the trace that was running before.
    """
    changes = StateChanges(_CHANGES.get(), outside)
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
                [_CLONE_CHOICE, _FUNCTIONAL_CHOICE],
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


def is_watched(value: object) -> bool:
    """Whether the current trace compares the state of ``value``."""
    changes = _CHANGES.get()
    return changes is not None and changes.is_watched(value)


def trace_module_state(function: Callable[..., Any], *specs: Any) -> ClosedJaxpr:
    """Trace ``function``, which can change the state of modules."""
    recorded: list[StateChanges] = []
    outside = current_trace()
    names = active_source_names()

    def traced(*values: Any) -> tuple[Any, Sequence[Any]]:
        with watch_module_state(names, outside=outside) as changes:
            recorded[:] = [changes]
            result = function(*values)
            if names is not None and changes.watches_linen:
                names.search_again()  # ``setup`` can have computed arrays.
            # JAX reads the result later, when its variables have their old values again.
            result = jax.tree.map(lambda leaf: leaf, result)
            return result, changes.assigned_arrays()

    name_in_errors(traced, function)
    with linen.intercept_methods(_set_up):
        closed = jax.make_jaxpr(traced)(*specs)
    return recorded[0].checked_results(closed)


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
                raise changes._explain_variable(variable, names)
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
                    raise changes._explain_attribute(module.module, name, names)
                self._contents.append(_NewContent(module, name, value))
            if module.new_kinds is not None:
                content = _NewContent(module, module.KINDS, module.new_kinds)
                self._contents.append(content)
        for container in changes._containers.values():
            if not container.is_changed:
                continue
            old_entries, entries = container.entries, container.contents()
            name = _full_name(container.names, container.owner, container.attribute)
            value = self._split(
                [*old_entries.values()], [*entries.values()], name, None, flags
            )
            if value is None:
                raise changes._explain_container(container)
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
        closed, used = _without_marks(ordered, len(returned) + others)
        self._report_counters(used | self._changes._counts_in_calls)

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
                unchanged = _same_constant(self._changes._counter_value(old), value)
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
                    self._surrounding._counts_in_calls.add(position)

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
