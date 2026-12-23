# jax2onnx/plugins/_runtime_flags.py

"""Names of the call arguments that become inputs of the exported model.

``to_onnx(..., input_params={"deterministic": True})`` passes the value while
tracing and also turns ``deterministic`` into a graph input. A patch sees only
the plain value, so it asks here whether the model may change it at run time.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Final, Iterator

from jax2onnx._compat.jax import Tracer

_RUNTIME_FLAGS: Final[ContextVar[frozenset[str]]] = ContextVar(
    "jax2onnx_runtime_flags", default=frozenset()
)


@contextmanager
def runtime_flag_scope(names: Iterable[str]) -> Iterator[None]:
    token = _RUNTIME_FLAGS.set(frozenset(names))
    try:
        yield
    finally:
        _RUNTIME_FLAGS.reset(token)


def runtime_flags() -> frozenset[str]:
    """Return the names of the call arguments that are inputs of the model."""
    return _RUNTIME_FLAGS.get()


def is_runtime_flag(name: str, value: object) -> bool:
    """Whether the exported model decides about ``value`` when it runs."""
    return isinstance(value, Tracer) or name in runtime_flags()
