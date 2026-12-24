# jax2onnx/_compat/flax.py

"""Access to Flax NNX internals for which Flax has no public API.

Flax lets a module change its variables only at the trace level that created
them. An export traces a model that was created outside of the trace, so it has
to move the model to its own level and to restore the model afterwards.
"""

from __future__ import annotations

from typing import Any, TypeAlias

from flax import nnx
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
    """A variable with the value and the trace level that it has now."""

    def __init__(self, variable: nnx.Variable[Any]) -> None:
        self.variable = variable
        self.value: Any = variable.get_raw_value()
        self._level = variable._trace_state
        self._metadata = variable._var_metadata
        self._metadata_items = dict(self._metadata)

    def set_level(self, level: TraceState) -> None:
        object.__setattr__(self.variable, "_trace_state", level)

    def set_value(self, value: Any) -> None:
        object.__setattr__(self.variable, "_raw_value", value)

    def assign(self, value: Any) -> None:
        """Assign a value where the variable may be changed, as Flax does."""
        _check_level(self._level, self.variable)
        self.set_value(value)

    def restore(self) -> None:
        self.set_level(self._level)
        self.set_value(self.value)
        self._metadata.clear()
        self._metadata.update(self._metadata_items)
        object.__setattr__(self.variable, "_var_metadata", self._metadata)


class SavedModule:
    """A module, or another NNX pytree, with the attributes that it has now."""

    def __init__(self, module: nnx.Pytree) -> None:
        self.module = module
        self._attributes = dict(vars(module))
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
        """The saved attributes."""
        return self._public(self._attributes)

    @property
    def current_attributes(self) -> dict[str, Any]:
        return self._public(vars(self.module))

    def set_level(self, level: TraceState) -> None:
        self._state._trace_state = level

    def assign(self, name: str, value: Any) -> None:
        """Assign an attribute where the module may be changed, as Flax does."""
        _check_level(self._level, self.module)
        vars(self.module)[name] = value

    def remove(self, name: str) -> None:
        _check_level(self._level, self.module)
        del vars(self.module)[name]

    def restore(self) -> None:
        self.set_level(self._level)
        attributes = vars(self.module)
        attributes.clear()
        attributes.update(self._attributes)
