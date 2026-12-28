# jax2onnx/plugins/flax/_carried_state.py

"""Carry the state that a model changes from one run of the exported model to the next.

An ONNX model has no memory. An array that a call replaces in a module, such as a cache,
therefore becomes an input and an output of the exported model. A first trace shows which
arrays these are. In the next trace they are inputs. The new value of another array can
depend on them, so this continues until no other array changes. The last trace describes
every call, because it did not know the value of any array that changes.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, TypeVar

from flax import linen
import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import (
    ClosedJaxpr,
    atom_position,
    constant_atom,
    current_trace,
    forwarded_atoms,
    live_equations,
)
from jax2onnx.converter.faithfulness import UnfaithfulExportError
from jax2onnx.converter.pytree_io import leaves_with_paths
from jax2onnx.converter.source_names import SourceNames, active_source_names
from jax2onnx.plugins._announcements import Change, announce
from jax2onnx.plugins._function_calls import computed_from_inputs
from jax2onnx.plugins._module_state import (
    CarriedState,
    StateArray,
    TracedProgram,
    name_in_errors,
)
from jax2onnx.plugins.jax.random._prng_mode import (
    announce_random_numbers,
    threefry_enabled,
)

from ._module_state import (
    ONCE_CHOICE,
    Assignment,
    Place,
    StateChanges,
    interrupt_setup,
    report_structure,
    same_constant,
    used_counters,
    watch_argument,
    watch_module_state,
    without_marks,
    without_unused_constants,
)

_Result = TypeVar("_Result")

# How often the type of a state can change until it stays the same.
_MAX_TYPES: Final[int] = 3
_VALUE_ERRORS: Final[tuple[type[Exception], ...]] = (
    jax.errors.ConcretizationTypeError,
    jax.errors.TracerArrayConversionError,
    jax.errors.TracerBoolConversionError,
    jax.errors.TracerIntegerConversionError,
)


@dataclass(frozen=True)
class _Change:
    """An array that a call replaces."""

    assignment: Assignment
    old: Any  # The atom of the old value, or None for a constant.
    new: Any  # The atom of the new value.
    # Whether an input or a result of the function has the new value.
    is_available: bool
    # Whether the export stopped here before version 0.24.
    is_lost: bool

    @property
    def place(self) -> Place:
        assert self.assignment.place is not None
        return self.assignment.place

    @property
    def spec(self) -> jax.ShapeDtypeStruct:
        """The type of the state in later calls."""
        aval = self.new.aval
        return jax.ShapeDtypeStruct(aval.shape, aval.dtype, weak_type=aval.weak_type)


class _Trace:
    """A trace of ``function`` in which some arrays of its modules are inputs."""

    def __init__(
        self,
        function: Callable[..., Any],
        specs: Sequence[Any],
        inputs: Mapping[Place, jax.ShapeDtypeStruct],
        paths: Sequence[Any] | None = None,
    ) -> None:
        """``paths`` are the places of the results, if an earlier trace found them."""
        recorded: list[tuple[StateChanges, Sequence[Any]]] = []
        outside, names = current_trace(), active_source_names()

        def traced(*values: Any) -> tuple[list[Any], list[Any], list[Any]]:
            state = dict(zip(inputs, values[len(specs) :], strict=True))
            with watch_module_state(names, outside=outside, inputs=state) as changes:
                result = function(*values[: len(specs)])
                if names is not None and changes.watches_linen:
                    names.search_again()  # ``setup`` can have computed arrays.
                if changes.has_drawn:
                    # The counter of the calls is a number that Flax hashes in Python.
                    announce_random_numbers(Change.REPEATED_NUMBERS)
                # The variables in the result get their old values back after this.
                results = dict(leaves_with_paths(result))
                # A number of a returned module is an array if it is an input here.
                kept = [*results] if paths is None else paths
                recorded[:] = [(changes, kept)]
                return [results[path] for path in kept], *changes.assigned_arrays()

        name_in_errors(traced, function)
        with linen.intercept_methods(interrupt_setup):
            closed = jax.make_jaxpr(traced)(*specs, *inputs.values())
        ((changes, self.paths),) = recorded
        self.inputs = inputs
        self.changes: list[_Change] = []
        self._read(closed, changes)

    def _read(self, closed: ClosedJaxpr, changes: StateChanges) -> None:
        """Find the results of ``function`` and the arrays that it replaced."""
        assignments = changes.assignments
        # The old values that are arrays of the trace follow the new ones.
        is_traced = [a.place is not None and a.old is None for a in assignments]
        count = len(closed.jaxpr.outvars) - len(assignments) - sum(is_traced)
        others = sum(a.random_count is None for a in assignments)
        # The next random numbers of the model matter only if something depends on them.
        lost_counters: set[int] = set()
        used: set[int] = set()
        if threefry_enabled():  # The random operators of ONNX ignore the key.
            in_calls = changes.counts_in_calls
            lost_counters = used_counters(closed.jaxpr, count) | in_calls
            used = used_counters(closed.jaxpr, count + others) | in_calls
        closed = without_marks(closed)
        jaxpr = closed.jaxpr
        self.closed = closed
        self.arguments = jaxpr.invars[: len(jaxpr.invars) - len(self.inputs)]
        self.states = dict(zip(self.inputs, jaxpr.invars[len(self.arguments) :]))
        self.results = jaxpr.outvars[:count]
        sources = forwarded_atoms(jaxpr, jaxpr.outvars)
        known = {id(atom) for atom in (*self.arguments, *sources[:count])}
        olds = iter(sources[count + len(assignments) :])
        computed: set[int] | None = None
        for assignment, new, traced in zip(assignments, sources[count:], is_traced):
            old = next(olds) if traced else None
            counter = assignment.random_count
            if new is old or (counter is not None and counter not in used):
                continue
            is_constant, value = constant_atom(closed, new)
            if is_constant and same_constant(assignment.old, value):
                continue
            is_available = id(new) in known
            if assignment.place is None:
                # A program can create what it needs again, such as a table of positions.
                if computed is None:
                    computed = computed_from_inputs(jaxpr)
                if id(new) in computed:
                    report_structure(
                        assignment.location, is_available or assignment.is_announced
                    )
                continue
            is_lost = not (is_available or assignment.is_announced) and (
                counter is None or counter in lost_counters
            )
            self.changes.append(_Change(assignment, old, new, is_available, is_lost))

    def state(self) -> list[_Change]:
        """The changes that the next run has to know.

        It needs no array that nothing reads before it is replaced, unless only the
        exported model could tell the new value.
        """
        kept = sorted(self.changes, key=_order)
        while True:
            atoms = [*self.results, *(change.new for change in kept)]
            live = live_equations(
                self.closed.jaxpr.replace(outvars=atoms), results=len(atoms)
            )
            read = {id(atom) for eqn in live for atom in eqn.invars}
            read.update(map(id, atoms))
            needed = [
                change
                for change in kept
                if not change.is_available
                or (change.place in self.states and id(change.old) in read)
            ]
            if len(needed) == len(kept):
                return kept
            kept = needed

    def program(
        self,
        state: Sequence[_Change] = (),
        values: Mapping[Place, Any] = MappingProxyType({}),
    ) -> TracedProgram:
        """The traced function; ``state`` are its last inputs and results.

        ``values`` holds the present value of each array that is an input of the trace.
        """
        jaxpr = self.closed.jaxpr
        inputs = [*self.arguments]
        carried: list[CarriedState] = []
        for change in state:
            location = change.assignment.location
            is_new_input = change.place in values
            if is_new_input:
                position: int | None = len(inputs)
                inputs.append(self.states[change.place])
            else:  # The old value is an argument, such as declared state.
                position = atom_position(self.arguments, change.old)
            assert position is not None
            value = values.get(change.place)
            carried.append(
                CarriedState(
                    location.name, location.path_in_graph, position, is_new_input, value
                )
            )
        kept = set(map(id, inputs))
        constants = {
            var: values[place]
            for place, var in self.states.items()
            if id(var) not in kept
        }
        jaxpr = jaxpr.replace(
            invars=inputs,
            constvars=[*jaxpr.constvars, *constants],
            outvars=[*self.results, *(change.new for change in state)],
        )
        closed = ClosedJaxpr(jaxpr, [*self.closed.consts, *constants.values()])
        return TracedProgram(without_unused_constants(closed), tuple(carried))


def _order(change: _Change) -> tuple[Any, ...]:
    """Sort the inputs by their names, and the layers in them by their numbers."""
    parts = change.assignment.location.name.split(".")
    numbered = [(int(p) if p.isdecimal() else -1, p) for p in parts]
    return numbered, change.place.holder


def _names(changes: Sequence[_Change]) -> str:
    names = [f"'{change.assignment.location.name}'" for change in changes[:3]]
    return ", ".join(names) + (" and others" if len(changes) > 3 else "")


def _later_calls(
    function: Callable[..., Any], specs: Sequence[Any], trace: _Trace
) -> tuple[_Trace, dict[Place, Any]]:
    """Trace the function with all arrays as inputs that a call replaces.

    Return also the present values of these arrays.
    """
    inputs: dict[Place, jax.ShapeDtypeStruct] = {}
    values: dict[Place, Any] = {}
    types: Counter[Place] = Counter()
    changed: list[_Change] = []
    while True:
        found = {
            change.place: change
            for change in trace.changes
            # Declared state is an input anyway.
            if (change.old is None or change.place in inputs)
            and inputs.get(change.place) != change.spec
        }
        if not found:
            break
        for place, change in found.items():
            if place not in inputs:
                values[place] = change.assignment.old
                changed.append(change)
            types[place] += 1
            old, new = np.shape(values[place]), change.spec.shape
            if old != new or types[place] > _MAX_TYPES:
                raise _varying_type(change, old, new)
            inputs[place] = change.spec
        try:
            trace = _Trace(function, specs, inputs, trace.paths)
        except _VALUE_ERRORS as error:
            location = changed[0].assignment.location
            raise UnfaithfulExportError(
                location.operation,
                f"it changes its state {_names(changed)} while it runs, and Python code "
                "reads it, for example in an if statement. The exported model cannot run "
                "Python code.",
                [
                    "use JAX operations with this state, such as jnp.where",
                    ONCE_CHOICE,
                    location.COPY_CHOICE,
                ],
            ) from error
        except UnfaithfulExportError:
            raise
        except Exception as error:
            error.add_note(
                f"The model changes its state {_names(changed)} while it runs. So this "
                "state is an input of the exported model, and its value is not known "
                "during the export. To proceed, "
                f"{changed[0].assignment.location.COPY_CHOICE}."
            )
            raise
    return trace, {
        change.place: _present_value(change, values[change.place], inputs[change.place])
        for change in changed
    }


def _varying_type(change: _Change, old: object, new: object) -> UnfaithfulExportError:
    location = change.assignment.location
    kind = "shape" if old != new else "type"
    detail = f" from {old} to {new}" if old != new else ""
    return UnfaithfulExportError(
        location.operation,
        f"the {kind} of its state '{location.name}' changes{detail} while it runs. An "
        "exported model can only carry state that keeps its shape and its type.",
        [
            "use an array with room for all entries, and count those that are in use",
            location.COPY_CHOICE,
        ],
    )


def _present_value(change: _Change, value: Any, spec: jax.ShapeDtypeStruct) -> Any:
    """The present value as an array with the type that it has in later calls."""
    array = jnp.asarray(value)
    if array.dtype == spec.dtype:
        return array
    converted = array.astype(spec.dtype)
    if not jnp.array_equal(converted, array, equal_nan=True):
        raise _varying_type(change, array.dtype, spec.dtype)
    return converted


def _keeps_outputs(changes: Sequence[_Change]) -> bool:
    """Whether the exported model must not get further outputs.

    Until version 1.0, this is so if the model could be exported before.
    """
    return not any(change.is_lost for change in changes)


def trace_module_state(function: Callable[..., Any], *specs: Any) -> TracedProgram:
    """Trace ``function``. The arrays that it changes in modules become inputs and results."""
    first = _Trace(function, specs, {})
    if not first.changes:
        return first.program()
    if not _keeps_outputs(first.changes):
        last, values = _later_calls(function, specs, first)
        return last.program(last.state(), values)
    try:
        state = _later_calls(function, specs, first)[0].state()
    except Exception:
        state = first.changes
    if state:
        announce(Change.STATE)
    return first.program()


def call_with_state(
    function: Callable[..., Any],
    args: Sequence[Any],
    kwargs: Mapping[str, Any],
    read: Callable[[Any], _Result],
) -> tuple[_Result, list[StateArray]]:
    """Call ``function``, and ``read`` its result; its modules keep their old state."""
    names = SourceNames(function)
    with (
        watch_module_state(names, outside=current_trace()) as changes,
        linen.intercept_methods(interrupt_setup),
    ):
        for argument in args:
            watch_argument(argument)
        before = changes.present_arrays()
        result = read(function(*args, **kwargs))
        before |= changes.arrays_of_setup()
        after = changes.present_arrays()
    state = [
        StateArray(name, old, after.get(place, (name, old))[1])
        for place, (name, old) in before.items()
    ]
    # Names can be the same. The exported model counts only the arrays that change.
    return result, sorted(state, key=lambda array: array.new is array.old)
