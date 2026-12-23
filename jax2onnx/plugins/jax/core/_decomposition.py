# jax2onnx/plugins/jax/core/_decomposition.py

"""Lower a primitive through simpler JAX operations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from jax2onnx._compat.jax import JaxprEqn, trace_decomposition
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.core.jit import JitPlugin


def lower_decomposition(
    ctx: LoweringContextProtocol,
    eqn: JaxprEqn,
    decomposition: Callable[..., Any],
    **params: Any,
) -> None:
    """Lower ``eqn`` as the operations that ``decomposition`` applies.

    ``decomposition`` takes the operands of the equation and ``params``, and
    returns results of the same shapes and types.
    """
    closed = trace_decomposition(
        decomposition, [var.aval for var in eqn.invars], params
    )
    for outer, inner in zip(eqn.outvars, closed.jaxpr.outvars, strict=True):
        if (outer.aval.shape, outer.aval.dtype) != (inner.aval.shape, inner.aval.dtype):
            raise ValueError(
                f"The decomposition of {eqn.primitive.name} returns {inner.aval} "
                f"instead of {outer.aval}"
            )
    JitPlugin().lower(ctx, eqn.replace(params={"jaxpr": closed}))
