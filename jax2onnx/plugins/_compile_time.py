# jax2onnx/plugins/_compile_time.py

"""Tell the exported program from everything else that JAX runs in the meantime.

An export replaces functions of JAX and of the model libraries in the whole process.
Their original versions still apply in other threads, and also in a
``jax.ensure_compile_time_eval()`` block, where a program can calculate a constant such
as a table of positions. Nothing of that reaches the model.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Final

import jax

from jax2onnx._compat.jax import Tracer, current_trace

# True in the thread that exports a program, while the functions are replaced. JAX keeps
# separate caches of compiled functions for each value.
PLUGIN_JIT_CONTEXT: Final = jax.make_user_context(default_value=False)

_SURROUNDING_TRACE: ContextVar[object | None] = ContextVar(
    "jax2onnx_surrounding_trace", default=None
)


def _is_exporting() -> bool:
    """Whether this thread exports a program."""
    return bool(PLUGIN_JIT_CONTEXT.value) or _SURROUNDING_TRACE.get() is not None


def is_outside_export(arguments: Any) -> bool:
    """Whether a call of a replaced function is no part of the exported program.

    The call can come from another thread. It can also come later, if a module imported
    the function during an export. An export itself computes constants with JAX.
    """
    if not _is_exporting():
        return True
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
        if not _is_exporting():
            with original():
                yield
            return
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
