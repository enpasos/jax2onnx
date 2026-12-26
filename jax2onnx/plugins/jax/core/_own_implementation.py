# jax2onnx/plugins/jax/core/_own_implementation.py

"""Lower a primitive without a plugin as the operations that JAX runs for it.

Some primitives only group further JAX operations. Examples are the calls of
``jax.custom_batching.custom_vmap`` and ``jax.lax.composite``, and the primitives of
other libraries.
"""

from __future__ import annotations

from collections.abc import Iterator

from jax2onnx._compat.jax import (
    ClosedJaxpr,
    Jaxpr,
    JaxprEqn,
    own_implementation,
    trace_decomposition,
)
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.core.jit import JitPlugin


def _equations(jaxpr: Jaxpr) -> Iterator[JaxprEqn]:
    """The equations of ``jaxpr`` and of the bodies inside it."""
    for eqn in jaxpr.eqns:
        yield eqn
        for param in eqn.params.values():
            for entry in param if isinstance(param, (tuple, list)) else (param,):
                body = getattr(entry, "jaxpr", entry)
                if isinstance(body, Jaxpr):
                    yield from _equations(body)


def _are_equal(eqn: JaxprEqn, other: JaxprEqn) -> bool:
    return (
        eqn.primitive is other.primitive
        and [var.aval for var in eqn.invars] == [var.aval for var in other.invars]
        and eqn.params == other.params
    )


class OwnImplementation:
    """The operations that compute one equation."""

    def __init__(self, operations: ClosedJaxpr) -> None:
        self._operations = operations

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        JitPlugin().lower(ctx, eqn.replace(params={"jaxpr": self._operations}))


def implementation_of(eqn: JaxprEqn) -> OwnImplementation | None:
    """Trace what JAX runs for ``eqn``. ``None`` means that XLA compiles it."""
    if eqn.primitive.name == "closed_call":
        # Before JAX 0.12, this implementation expects a function of its own.
        return OwnImplementation(eqn.params["call_jaxpr"])
    implementation = own_implementation(eqn.primitive)
    # An effect, such as a call of Python code, would happen during the export.
    if implementation is None or eqn.effects:
        return None
    operations = trace_decomposition(
        implementation, [var.aval for var in eqn.invars], eqn.params
    )
    if any(_are_equal(eqn, inner) for inner in _equations(operations.jaxpr)):
        return None
    return OwnImplementation(operations)
