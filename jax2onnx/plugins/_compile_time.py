# jax2onnx/plugins/_compile_time.py

"""Compute with concrete numbers in JAX itself while a program is exported.

A program can calculate a constant, for example a table of positions, in a
``jax.ensure_compile_time_eval()`` block. Nothing of it reaches the model, so
the original functions of JAX and of the model libraries apply there.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Final

import jax

from jax2onnx._compat.jax import Tracer, current_trace

# JAX keeps separate caches of compiled functions for each value.
PLUGIN_JIT_CONTEXT: Final = jax.make_user_context(default_value=False)

_SURROUNDING_TRACE: ContextVar[object | None] = ContextVar(
    "jax2onnx_surrounding_trace", default=None
)


def computes_now(arguments: Any) -> bool:
    """Whether a call with ``arguments`` computes numbers instead of tracing."""
    surrounding = _SURROUNDING_TRACE.get()
    if surrounding is None:
        return False
    # Inside the block, jax.jit, jax.grad and lax.scan have traces of their own.
    return current_trace() is not surrounding or not any(
        isinstance(leaf, Tracer) for leaf in jax.tree.leaves(arguments)
    )


def original_results(function: Callable[[], Any]) -> Any:
    """Shapes and dtypes of the results of ``function`` without the plugins."""
    token = _SURROUNDING_TRACE.set(current_trace())
    try:
        with PLUGIN_JIT_CONTEXT(False):
            return jax.eval_shape(function)
    finally:
        _SURROUNDING_TRACE.reset(token)


@contextmanager
def original_functions_at_compile_time() -> Iterator[None]:
    """Make ``jax.ensure_compile_time_eval`` also turn off the plugins."""
    original = jax.ensure_compile_time_eval

    @contextmanager
    def ensure_compile_time_eval() -> Iterator[None]:
        token = _SURROUNDING_TRACE.set(current_trace())
        try:
            with PLUGIN_JIT_CONTEXT(False), original():
                yield
        finally:
            _SURROUNDING_TRACE.reset(token)

    setattr(jax, "ensure_compile_time_eval", ensure_compile_time_eval)
    try:
        yield
    finally:
        setattr(jax, "ensure_compile_time_eval", original)
