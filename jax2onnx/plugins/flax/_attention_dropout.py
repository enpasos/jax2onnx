# jax2onnx/plugins/flax/_attention_dropout.py

"""Let a flag of the model decide about the dropout inside the attention of Flax.

Flax asks in Python code whether this dropout is active, so a flag that the model
reads when it runs would have no effect. With such a flag, Flax computes the attention
weights without dropout, and a dropout primitive that reads the flag follows.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
import functools
import inspect
from typing import Any, Final

from jax2onnx._compat.jax import Primitive
from jax2onnx.plugins._runtime_flags import is_runtime_flag

_NO_LAYER: Final[object] = object()
# What the current attention layer received as ``deterministic``. Its function for the
# weights cannot see whether the value comes from the call or from an attribute.
_RECEIVED: Final[ContextVar[Any]] = ContextVar(
    "jax2onnx_attention_flag", default=_NO_LAYER
)


def deciding_flag(deterministic: Any) -> Any | None:
    """The flag of the model that decides about the dropout of an attention, if any."""
    received = _RECEIVED.get()
    flag = deterministic if received is _NO_LAYER else received
    return flag if is_runtime_flag("deterministic", flag) else None


def attention_layer(
    call: Callable[..., Any], original: Callable[..., Any]
) -> Callable[..., Any]:
    """Wrap ``call``, a replacement of the method ``original`` of an attention layer."""
    signature = inspect.signature(original)
    position = list(signature.parameters).index("deterministic")

    @functools.wraps(call)
    def with_flag(*args: Any, **kwargs: Any) -> Any:
        if _RECEIVED.get() is not _NO_LAYER:  # A layer calls its base class.
            return call(*args, **kwargs)
        flag = signature.bind(*args, **kwargs).arguments.get("deterministic")
        if is_runtime_flag("deterministic", flag):
            # Flax needs a value here. Without dropout, it draws no random numbers.
            if "deterministic" in kwargs:
                kwargs["deterministic"] = True
            else:
                args = (*args[:position], True, *args[position + 1 :])
        token = _RECEIVED.set(flag)
        try:
            return call(*args, **kwargs)
        finally:
            _RECEIVED.reset(token)

    return with_flag


def attention_weights(
    function: Callable[..., Any], dropout: Primitive
) -> Callable[..., Any]:
    """Wrap ``dot_product_attention_weights`` of Flax."""
    signature = inspect.signature(function)

    @functools.wraps(function)
    def with_dropout(*args: Any, **kwargs: Any) -> Any:
        call = signature.bind(*args, **kwargs)
        call.apply_defaults()
        options = call.arguments
        rate = options["dropout_rate"]
        flag = deciding_flag(options["deterministic"]) if rate else None
        if flag is None:
            return function(*args, **kwargs)
        options["deterministic"] = True
        weights = function(*call.args, **call.kwargs)
        # By default, the batch and the heads share one mask.
        shared = range(weights.ndim - 2) if options["broadcast_dropout"] else ()
        return dropout.bind(
            weights,
            flag,
            rate=float(rate),
            call_time=True,
            broadcast_dims=tuple(shared),
        )

    return with_dropout
