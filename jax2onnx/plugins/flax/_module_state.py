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

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import functools
from typing import Any, Final

from flax import linen, nnx
from flax.errors import TraceContextError
import jax
import numpy as np

from jax2onnx._compat.flax import SavedModule, SavedVariable, current_trace_level
from jax2onnx._compat.jax import (
    ClosedJaxpr,
    Primitive,
    Tracer,
    computed_constant,
    constant_atom,
    forwarded_atom,
    live_equations,
)
from jax2onnx.converter.faithfulness import UnfaithfulExportError
from jax2onnx.converter.pytree_io import keep_order
from jax2onnx.converter.source_names import SourceNames, active_source_names
from jax2onnx.plugins._module_state import CallState as CallStateProtocol
from jax2onnx.plugins._module_state import name_in_errors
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


@dataclass(frozen=True)
class _Assignment:
    """A new value of a variable or attribute; arrays are compared after the trace."""

    explain: Callable[[], UnfaithfulExportError]
    old: Any
    random_count: int | None = None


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


def _is_object(value: object) -> bool:
    return isinstance(value, (nnx.Variable, nnx.Pytree))


def _equal(first: object, second: object) -> bool:
    try:
        return type(first) is type(second) and bool(first == second)
    except (TypeError, ValueError):
        return False


def _new_arrays(old: object, new: object) -> list[tuple[Any, Any]] | None:
    """Pairs of replaced arrays; ``None`` if ``new`` differs in another way."""
    old_leaves, old_tree = jax.tree.flatten(old, is_leaf=_is_object)
    new_leaves, new_tree = jax.tree.flatten(new, is_leaf=_is_object)
    if old_tree != new_tree:
        return None
    replaced: list[tuple[Any, Any]] = []
    for before, after in zip(old_leaves, new_leaves):
        if before is after:
            continue
        if isinstance(after, (jax.Array, np.ndarray)):
            replaced.append((before, after))
        elif _is_object(before) or _is_object(after) or not _equal(before, after):
            return None
    return replaced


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


class _LinenCounters:
    """Counters of the random numbers in a Flax Linen scope and in its children.

    The scopes hold these nested dictionaries, so they stay the same objects.
    """

    def __init__(self, counters: dict[Any, Any]) -> None:
        self._counters = counters
        self._saved = self.values

    @property
    def values(self) -> dict[Any, Any]:
        def copied(counters: dict[Any, Any]) -> dict[Any, Any]:
            return {
                key: copied(value) if isinstance(value, dict) else value
                for key, value in counters.items()
            }

        return copied(self._counters)

    def assign(self, values: dict[Any, Any]) -> None:
        """Write ``values``. A counter that is not among them is new and starts at 0."""

        def write(counters: dict[Any, Any], values: dict[Any, Any]) -> None:
            for key, value in counters.items():
                if isinstance(value, dict):
                    write(value, values.get(key, {}))
                else:
                    counters[key] = values.get(key, 0)

        write(self._counters, values)

    def restore(self) -> None:
        self.assign(self._saved)


class StateChanges:
    """Compare the modules of a callable before and after one trace of it."""

    def __init__(self, surrounding: StateChanges | None = None) -> None:
        self._surrounding = surrounding
        self._level = current_trace_level()
        self._variables: list[tuple[SavedVariable, SourceNames]] = []
        self._positions: dict[int, int] = {}
        self._modules: list[tuple[SavedModule, SourceNames]] = []
        self._linen_counters: dict[int, _LinenCounters] = {}
        self._assignments: list[_Assignment] = []
        self._watched: set[int] = set()
        # The marked counters of random streams, and their values.
        self._counters: dict[int, tuple[Any, Any]] = {}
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
                if isinstance(value, nnx.RngCount):
                    counter = self._counter_value(saved.value)
                    saved.set_value(self._mark_counter(counter, len(self._variables)))
                self._positions[id(value)] = len(self._variables)
                self._variables.append((saved, names))
            elif isinstance(value, nnx.Pytree):
                saved = SavedModule(value)
                self._modules.append((saved, names))
            else:
                if isinstance(value, linen.Module) and value.scope is not None:
                    counters = value.scope.root.rng_counters
                    if id(counters) not in self._linen_counters:
                        self._linen_counters[id(counters)] = _LinenCounters(counters)
                continue
            saved.set_level(self._level)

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
        for counters in self._linen_counters.values():
            counters.restore()
        self._counters.clear()  # They belong to the trace, which ends here.

    def assigned_arrays(self) -> list[Any]:
        """Return every array that replaced another one, as results of the trace."""
        self._assignments = []
        arrays: list[Any] = []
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
        replaced = _new_arrays(old, new)
        if replaced is None:
            raise explain()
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
        for assignment, atom in zip(self._assignments, jaxpr.outvars[count:]):
            if not random_counts.issuperset({assignment.random_count} - {None}):
                continue
            source = forwarded_atom(jaxpr, atom)
            if any(source is kept for kept in (*jaxpr.invars, *results)):
                continue
            is_constant, value = constant_atom(closed, source)
            if not is_constant or not _same_constant(assignment.old, value):
                raise assignment.explain()
        return closed.replace(jaxpr=jaxpr.replace(outvars=jaxpr.outvars[:count]))

    def _explain_variable(
        self, variable: nnx.Variable[Any], names: SourceNames
    ) -> UnfaithfulExportError:
        return _lost_variable(_owner_of(variable, names), variable)

    def _explain_attribute(
        self, module: nnx.Pytree, attribute: str, names: SourceNames
    ) -> UnfaithfulExportError:
        return UnfaithfulExportError(
            _owner_of(module, names),
            f"it changes its attribute '{attribute}' while it runs. The exported "
            "model would lose that change.",
            [_FUNCTIONAL_CHOICE],
        )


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


@contextmanager
def watch_module_state(
    *callables: SourceNames | None,
) -> Iterator[StateChanges]:
    """Take the modules of ``callables`` into the current trace."""
    changes = StateChanges(_CHANGES.get())
    token = _CHANGES.set(changes)
    try:
        for names in callables:
            if names is not None:
                changes.watch(names)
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

    def traced(*values: Any) -> tuple[Any, Sequence[Any]]:
        with watch_module_state(active_source_names()) as changes:
            recorded[:] = [changes]
            result = function(*values)
            return result, changes.assigned_arrays()

    name_in_errors(traced, function)
    closed = jax.make_jaxpr(traced)(*specs)
    return recorded[0].checked_results(closed)


@dataclass(frozen=True)
class _Place:
    """Place of an array that a call computed in the new content of an object."""

    index: int


@dataclass(frozen=True)
class _NewContent:
    """A new value of a variable, or a new attribute of a module."""

    target: SavedVariable | SavedModule
    attribute: str
    value: Any  # with places instead of arrays; `_REMOVED` for a deleted attribute


@dataclass(frozen=True)
class _NewVariable:
    """A variable that a call created, for example to record a value with sow."""

    variable: nnx.Variable[Any]
    value: Any


_REMOVED: Final[object] = object()


class CallState(CallStateProtocol):
    """What an ``@onnx_function`` call changed in the modules that it can reach.

    The body of the function is traced on its own. In JAX, a call can also write
    to its modules, for example the running statistics of a normalization. Such
    a new array becomes one more result of the function, and the surrounding
    trace then assigns it, as if the function had run there.
    """

    def __init__(self, changes: StateChanges, surrounding: StateChanges | None) -> None:
        self._changes = changes
        self._surrounding = surrounding
        self._contents: list[_NewContent] = []
        self._old: list[Any] = []  # the replaced content for each new array
        self._names: list[str] = []
        self._counter: list[int | None] = []
        self._values: list[Any] = []
        self._linen_counters: list[tuple[_LinenCounters, dict[Any, Any]]] = []

    def collect(self, flags: Sequence[Any]) -> list[Any]:
        """Find the new contents after the call, and return their arrays.

        ``flags`` are flags of the model in this trace. A module cannot store one: the
        program around the call would read the value that the flag has now, and the
        user of the model can choose the other one.
        """
        arrays: list[Any] = []

        def split(old: Any, new: Any, name: str, counter: int | None) -> Any | None:
            kept = {id(leaf) for leaf in jax.tree.leaves(old, is_leaf=_is_object)}
            leaves, treedef = jax.tree.flatten(new, is_leaf=_is_object)
            places = []
            for leaf in leaves:
                if id(leaf) in kept or not isinstance(leaf, (jax.Array, np.ndarray)):
                    if self._changes.is_watched(leaf) or not _is_object(leaf):
                        places.append(leaf)
                    elif isinstance(leaf, nnx.Variable):
                        content = split(None, leaf.get_raw_value(), name, None)
                        places.append(_NewVariable(leaf, content))
                    else:
                        return None
                    continue
                if any(leaf is flag for flag in flags):
                    raise ValueError("A module stores a flag of the model")
                places.append(_Place(len(arrays)))
                arrays.append(leaf)
                self._old.append(old if treedef.num_leaves == 1 else None)
                self._names.append(name)
                self._counter.append(counter)
            return keep_order(new, jax.tree.unflatten(treedef, places))

        changes = self._changes
        self._linen_counters = [
            (counters, counters.values) for counters in changes._linen_counters.values()
        ]
        for index, (saved, names) in enumerate(changes._variables):
            variable = saved.variable
            new = variable.get_raw_value()
            counter = index if isinstance(variable, nnx.RngCount) else None
            old = saved.value
            if new is old or (counter is not None and id(new) in changes._counters):
                continue
            value = split(old, new, names.path(variable) or "state", counter)
            if value is None:
                raise changes._explain_variable(variable, names)
            self._contents.append(_NewContent(saved, "", value))
        for module, names in changes._modules:
            before, after = module.attributes, module.current_attributes
            for name in {**before, **after}:
                new = after.get(name, _REMOVED)
                if new is before.get(name, _REMOVED):
                    continue
                path = names.path(module.module)
                value = split(
                    before.get(name), new, f"{path}.{name}" if path else name, None
                )
                if value is None:
                    raise changes._explain_attribute(module.module, name, names)
                self._contents.append(_NewContent(module, name, value))
        return arrays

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
        self._values = [None] * count
        kept: list[Any] = []
        names: list[str] = []
        for index, atom in zip(order, jaxpr.outvars[len(returned) :]):
            source = forwarded_atom(jaxpr, atom)
            position = next(
                (i for i, var in enumerate(jaxpr.invars) if var is source), None
            )
            is_constant, value = constant_atom(closed, source)
            if self._counter[index] is not None and not is_constant:
                is_constant, value = computed_constant(closed, source)
            if position is not None:
                self._values[index] = operands[position]
            elif is_constant:
                old = self._old[index]
                unchanged = _same_constant(self._changes._counter_value(old), value)
                self._values[index] = old if unchanged else value
            else:
                self._values[index] = _Place(len(kept))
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

    def assign(self, arrays: Sequence[Any]) -> None:
        """Write the new contents; ``arrays`` are the additional results."""
        values = [
            arrays[value.index] if isinstance(value, _Place) else value
            for value in self._values
        ]

        def filled(content: Any) -> Any:
            def fill(leaf: Any) -> Any:
                if isinstance(leaf, _Place):
                    return values[leaf.index]
                if isinstance(leaf, _NewVariable):
                    created = SavedVariable(leaf.variable)
                    created.set_level(current_trace_level())
                    created.set_value(filled(leaf.value))
                    return leaf.variable
                return leaf

            return keep_order(content, jax.tree.map(fill, content, is_leaf=_is_object))

        for content in self._contents:
            target = content.target
            if isinstance(target, SavedModule):
                if content.value is _REMOVED:
                    target.remove(content.attribute)
                    continue
                value = filled(content.value)
                if value is not target.attributes.get(content.attribute, _REMOVED):
                    target.assign(content.attribute, value)
                continue
            value = filled(content.value)
            if value is not target.value:
                target.assign(self._marked(target.variable, value))
        for counters, new in self._linen_counters:
            counters.assign(new)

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


def _trace_call(
    function: Callable[..., Any],
    modules: Sequence[SourceNames | None],
    *specs: Any,
    flags: int,
) -> tuple[ClosedJaxpr, CallState]:
    states: list[CallState] = []

    def traced(*values: Any) -> tuple[Any, Sequence[Any]]:
        surrounding = _CHANGES.get()
        with watch_module_state(*modules) as changes:
            state = CallState(changes, surrounding)
            result = function(*values)
            states[:] = [state]
            return result, state.collect(values[len(values) - flags :])

    name_in_errors(traced, function)
    return jax.make_jaxpr(traced)(*specs), states[0]
