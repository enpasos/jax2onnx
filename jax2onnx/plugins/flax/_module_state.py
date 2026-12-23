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

from flax import nnx
from flax.errors import TraceContextError
import jax
import numpy as np

from jax2onnx._compat.flax import SavedModule, SavedVariable, current_trace_level
from jax2onnx._compat.jax import (
    ClosedJaxpr,
    Primitive,
    constant_atom,
    forwarded_atom,
    live_equations,
)
from jax2onnx.converter.faithfulness import UnfaithfulExportError
from jax2onnx.converter.source_names import SourceNames, active_source_names
from jax2onnx.plugins.jax.random._prng_mode import NATIVE_RANDOM_CHOICE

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
    new: Any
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
    jaxpr = jaxpr.replace(eqns=equations, outvars=unmarked(jaxpr.outvars))
    return closed.replace(jaxpr=jaxpr), used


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
    if not isinstance(first, (jax.Array, np.ndarray)):
        return False
    if first.shape != second.shape or first.dtype != second.dtype:
        return False
    if jax.dtypes.issubdtype(first.dtype, jax.dtypes.prng_key):
        first, second = jax.random.key_data(first), jax.random.key_data(second)
    return bool(np.array_equal(np.asarray(first), np.asarray(second)))


class StateChanges:
    """Compare the modules of a callable before and after one trace of it."""

    def __init__(self) -> None:
        self._level = current_trace_level()
        self._variables: list[tuple[SavedVariable, SourceNames]] = []
        self._modules: list[tuple[SavedModule, SourceNames]] = []
        self._assignments: list[_Assignment] = []
        self._watched: set[int] = set()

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
                    saved.set_value(
                        _RANDOM_COUNT.bind(saved.value, index=len(self._variables))
                    )
                self._variables.append((saved, names))
            elif isinstance(value, nnx.Pytree):
                saved = SavedModule(value)
                self._modules.append((saved, names))
            else:
                continue
            saved.set_level(self._level)

    def restore(self) -> None:
        for module, _ in self._modules:
            module.restore()
        for variable, _ in self._variables:
            variable.restore()

    def assigned_arrays(self) -> list[Any]:
        """Return every array that replaced another one, as results of the trace."""
        self._assignments = []
        for index, (saved, names) in enumerate(self._variables):
            variable = saved.variable
            if isinstance(variable, nnx.Intermediate):
                continue
            self._compare(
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
                self._compare(
                    functools.partial(
                        self._explain_attribute, module.module, name, names
                    ),
                    before.get(name, self),
                    after.get(name, self),
                )
        return [assignment.new for assignment in self._assignments]

    def _compare(
        self,
        explain: Callable[[], UnfaithfulExportError],
        old: object,
        new: object,
        random_count: int | None = None,
    ) -> None:
        if old is new:
            return
        replaced = _new_arrays(old, new)
        if replaced is None:
            raise explain()
        self._assignments.extend(
            _Assignment(explain, before, after, random_count)
            for before, after in replaced
        )

    def checked_results(self, closed: ClosedJaxpr) -> ClosedJaxpr:
        """Return ``closed`` without the assigned arrays, which end its results.

        Raise an error if a new value would be lost: one that is neither the old
        value, nor an input, nor one of the results. The next random numbers of the
        model matter only if a result depends on them.
        """
        count = len(closed.jaxpr.outvars) - len(self._assignments)
        closed, random_counts = _without_marks(closed, count)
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

    def _module_at(self, path: str, names: SourceNames) -> str:
        """Describe the innermost module that holds the object at ``path``."""
        modules = {
            names.path(saved.module) or "": saved.module
            for saved, origin in self._modules
            if origin is names and isinstance(saved.module, nnx.Module)
        }
        parts = path.split(".")
        for length in range(len(parts), -1, -1):
            location = ".".join(parts[:length])
            if location in modules:
                kind = type(modules[location])
                library = kind.__module__.startswith("flax.nnx")
                name = f"nnx.{kind.__name__}" if library else kind.__name__
                return f"{name} at '{location}'" if location else name
        return "The function"

    def _explain_variable(
        self, variable: nnx.Variable[Any], names: SourceNames
    ) -> UnfaithfulExportError:
        operation = self._module_at(names.path(variable) or "", names)
        return _lost_variable(operation, variable)

    def _explain_attribute(
        self, module: nnx.Pytree, attribute: str, names: SourceNames
    ) -> UnfaithfulExportError:
        operation = self._module_at(names.path(module) or "", names)
        return UnfaithfulExportError(
            operation,
            f"it changes its attribute '{attribute}' while it runs. The exported "
            "model would lose that change.",
            [_FUNCTIONAL_CHOICE],
        )


def _lost_variable(
    operation: str, variable: nnx.Variable[Any]
) -> UnfaithfulExportError:
    if isinstance(variable, nnx.RngState):
        return UnfaithfulExportError(
            operation,
            "it draws new random numbers from the model's own stream on every call. "
            "The exported model would use the same random numbers each time.",
            [_INFERENCE_CHOICE, _FUNCTIONAL_CHOICE, NATIVE_RANDOM_CHOICE],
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


@contextmanager
def watch_module_state() -> Iterator[StateChanges]:
    """Take the modules of the exported callable into the current trace."""
    changes = StateChanges()
    names = active_source_names()
    token = _CHANGES.set(changes)
    try:
        if names is not None:
            changes.watch(names)
        yield changes
    except (TraceContextError, ValueError) as error:
        if isinstance(error, TraceContextError) or "different trace level" in str(
            error
        ):
            raise UnfaithfulExportError(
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


def trace_module_state(
    function: Callable[..., Any], *specs: Any
) -> tuple[ClosedJaxpr, Any]:
    """Trace ``function``; return its JAXPR and the structure of its result."""
    recorded: list[StateChanges] = []

    def traced(*values: Any) -> tuple[Any, Sequence[Any]]:
        with watch_module_state() as changes:
            recorded[:] = [changes]
            result = function(*values)
            return result, changes.assigned_arrays()

    closed, (result, _) = jax.make_jaxpr(traced, return_shape=True)(*specs)
    return recorded[0].checked_results(closed), result
