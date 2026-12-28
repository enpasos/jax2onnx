# jax2onnx/plugins/flax/_flag_announcements.py

"""Announce that more dropout layers of Flax will read the flag ``deterministic``.

Until version 1.0, only the dropout layers themselves make the flag an input of the
model. The dropout inside an attention keeps the value that the flag has in the export.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
import functools
import inspect
from typing import Any, Final

from jax2onnx._compat.jax import Tracer
from jax2onnx.plugins._announcements import Change, announce
from jax2onnx.plugins._runtime_flags import is_runtime_flag

_FLAG: Final[str] = "deterministic"
_NO_LAYER: Final[object] = object()
# What the current attention layer received as ``deterministic``. Its function for the
# weights cannot see whether the value comes from the call or from an attribute.
_RECEIVED: Final[ContextVar[Any]] = ContextVar(
    "jax2onnx_attention_flag", default=_NO_LAYER
)


def announce_flag(deterministic: Any) -> None:
    """Announce the change if a dropout receives the flag of the model."""
    received = _RECEIVED.get()
    if is_runtime_flag(_FLAG, deterministic if received is _NO_LAYER else received):
        announce(Change.FLAG, new_input=_FLAG)


def attention_layer(
    call: Callable[..., Any], original: Callable[..., Any]
) -> Callable[..., Any]:
    """Wrap ``call``, which replaces the method ``original`` of an attention layer."""
    signature = inspect.signature(original)

    @functools.wraps(call)
    def with_flag(*args: Any, **kwargs: Any) -> Any:
        if _RECEIVED.get() is not _NO_LAYER:  # A layer calls its base class.
            return call(*args, **kwargs)
        received = signature.bind(*args, **kwargs).arguments.get(_FLAG)
        if isinstance(received, Tracer) and args[0].dropout_rate:
            # The flag of an ONNX function. Flax needs its value and stops here.
            announce_flag(received)
        token = _RECEIVED.set(received)
        try:
            return call(*args, **kwargs)
        finally:
            _RECEIVED.reset(token)

    return with_flag


def attention_weights(function: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap ``dot_product_attention_weights`` of Flax, which applies the dropout."""
    signature = inspect.signature(function)

    @functools.wraps(function)
    def with_announcement(*args: Any, **kwargs: Any) -> Any:
        call = signature.bind(*args, **kwargs)
        call.apply_defaults()
        if call.arguments["dropout_rate"]:
            announce_flag(call.arguments[_FLAG])
        return function(*args, **kwargs)

    return with_announcement
