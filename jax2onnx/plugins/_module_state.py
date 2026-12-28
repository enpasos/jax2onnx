# jax2onnx/plugins/_module_state.py

"""Trace callables that can hold Flax modules, with or without Flax."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import partial
import inspect
from types import BuiltinFunctionType, FunctionType, MethodType
from typing import Any, Protocol, TypeVar

import jax

from jax2onnx._compat.jax import ClosedJaxpr
from jax2onnx.plugins._optional_libraries import is_usable

_Result = TypeVar("_Result")


def name_in_errors(wrapper: Callable[..., Any], function: Callable[..., Any]) -> None:
    """Let JAX name ``function`` in its errors when it traces ``wrapper``.

    JAX reads the name and the file of a function, also of one that a transformation
    such as ``jax.jit`` wraps. For another object, that function is its ``__call__``.
    """
    functions = (FunctionType, MethodType, BuiltinFunctionType, partial)
    wraps = inspect.getattr_static(function, "__wrapped__", None) is not None
    if not isinstance(function, functions) and not wraps:
        function = getattr(function, "__call__")
    setattr(wrapper, "__wrapped__", function)


def watch_module_state() -> AbstractContextManager[object]:
    """Take the modules of the exported callable into the current trace."""
    if not is_usable("flax"):
        return nullcontext()
    from jax2onnx.plugins.flax import _module_state

    return _module_state.watch_module_state()


def watch_callable(function: Callable[..., Any]) -> None:
    """Include modules that were created during the export, such as declared state."""
    if is_usable("flax"):
        from jax2onnx.plugins.flax import _module_state

        _module_state.watch_callable(function)


def watch_argument(value: object) -> None:
    """Include the modules in an argument of the exported callable."""
    if is_usable("flax") and not isinstance(value, jax.Array):
        from jax2onnx.plugins.flax import _module_state

        _module_state.watch_argument(value)


def is_watched(value: object) -> bool:
    """Whether ``value`` is a module that receives its new state after a call."""
    if not is_usable("flax"):
        return False
    from jax2onnx.plugins.flax import _module_state

    return _module_state.is_watched(value)


@dataclass(frozen=True)
class CarriedState:
    """An array that a call replaces, so that the next call needs the new one."""

    name: str  # The path in the model.
    path: str  # The path that a weight at this place has in the graph.
    position: int  # Of the input with the old value.
    # Whether this input follows those of the callable. It has the present value then.
    is_new_input: bool = False
    value: Any = None


@dataclass(frozen=True)
class TracedProgram:
    """A traced callable. The new values of ``state`` follow its results."""

    closed: ClosedJaxpr
    state: tuple[CarriedState, ...] = ()
    # The Flax NNX layers that change their state because they are in training mode.
    training: tuple[str, ...] = ()


def trace_module_state(function: Callable[..., Any], *specs: Any) -> TracedProgram:
    """Trace ``function``, which can change the state of modules."""
    if is_usable("flax"):
        from jax2onnx.plugins.flax import _carried_state

        return _carried_state.trace_module_state(function, *specs)
    return TracedProgram(jax.make_jaxpr(function)(*specs))


@dataclass(frozen=True)
class StateArray:
    """An array of a model before and after a call."""

    name: str  # The path in the model.
    old: Any
    new: Any


def call_with_state(
    function: Callable[..., Any],
    args: Sequence[Any],
    kwargs: Mapping[str, Any],
    read: Callable[[Any], _Result],
) -> tuple[_Result, list[StateArray]]:
    """Call ``function`` outside of an export, and ``read`` its result.

    Return also the arrays in its modules, those that the call replaced first. The
    modules get their old state back.
    """
    if is_usable("flax"):
        from jax2onnx.plugins.flax import _carried_state

        return _carried_state.call_with_state(function, args, kwargs, read)
    return read(function(*args, **kwargs)), []


class CallState(Protocol):
    """What a call changed in the modules that it can reach."""

    def select(
        self, closed: ClosedJaxpr, operands: Sequence[Any]
    ) -> tuple[ClosedJaxpr, list[str]]:
        """Keep only the new arrays that the function has to return, and name them."""

    def after_call(self) -> AbstractContextManager[None]:
        """Let Flax Linen modules hold the arrays that their ``setup`` computed."""

    def assign(self, arrays: Sequence[Any]) -> None:
        """Write the new contents; ``arrays`` are all results of the function."""


class _NoState:
    def select(
        self, closed: ClosedJaxpr, operands: Sequence[Any]
    ) -> tuple[ClosedJaxpr, list[str]]:
        return closed, []

    def after_call(self) -> AbstractContextManager[None]:
        return nullcontext()

    def assign(self, arrays: Sequence[Any]) -> None:
        pass


def trace_call_state(
    function: Callable[..., Any],
    objects: Callable[..., Any],
    *specs: Any,
    flags: int = 0,
) -> tuple[ClosedJaxpr, CallState]:
    """Trace a call that may change the modules that ``objects`` holds.

    The last ``flags`` arguments are flags of the model. The trace fails if a module
    stores one of them.
    """
    if is_usable("flax"):
        from jax2onnx.plugins.flax import _module_state

        return _module_state.trace_call_state(function, objects, *specs, flags=flags)
    return make_call_jaxpr(function, *specs), _NoState()


def make_call_jaxpr(function: Callable[..., Any], *specs: Any) -> ClosedJaxpr:
    """Trace a call that sets the precision of its operations itself.

    A double precision operand keeps its type, also if the call turns it off.
    """
    with jax.enable_x64(True):
        return jax.make_jaxpr(function)(*specs)
