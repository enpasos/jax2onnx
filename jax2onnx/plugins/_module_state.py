# jax2onnx/plugins/_module_state.py

"""Trace callables that can hold Flax NNX modules, with or without Flax."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Protocol

import jax

from jax2onnx._compat.jax import ClosedJaxpr
from jax2onnx.plugins._optional_libraries import is_usable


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


def trace_module_state(
    function: Callable[..., Any], *specs: Any
) -> tuple[ClosedJaxpr, Any]:
    """Trace ``function``; return its JAXPR and the structure of its result."""
    if is_usable("flax"):
        from jax2onnx.plugins.flax import _module_state

        return _module_state.trace_module_state(function, *specs)
    closed, result = jax.make_jaxpr(function, return_shape=True)(*specs)
    return closed, result


class CallState(Protocol):
    """What a call changed in the modules that it can reach."""

    def select(
        self, closed: ClosedJaxpr, operands: Sequence[Any]
    ) -> tuple[ClosedJaxpr, list[str]]:
        """Keep only the new arrays that the function has to return, and name them."""

    def assign(self, arrays: Sequence[Any]) -> None:
        """Write the new contents; ``arrays`` are the additional results."""


class _NoState:
    def select(
        self, closed: ClosedJaxpr, operands: Sequence[Any]
    ) -> tuple[ClosedJaxpr, list[str]]:
        return closed, []

    def assign(self, arrays: Sequence[Any]) -> None:
        pass


def trace_call_state(
    function: Callable[..., Any], objects: Callable[..., Any], *specs: Any
) -> tuple[ClosedJaxpr, CallState]:
    """Trace a call that may change the modules that ``objects`` holds."""
    if is_usable("flax"):
        from jax2onnx.plugins.flax import _module_state

        return _module_state.trace_call_state(function, objects, *specs)
    return jax.make_jaxpr(function)(*specs), _NoState()
