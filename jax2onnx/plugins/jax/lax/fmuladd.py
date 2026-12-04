# jax2onnx/plugins/jax/lax/fmuladd.py

"""Lower ``lax.fmuladd`` as a multiplication followed by an addition."""

from __future__ import annotations

from typing import cast

import jax

from jax2onnx._compat.jax import JaxprEqn, trace_decomposition
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core.jit import JitPlugin
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _multiply_then_add(a: jax.Array, b: jax.Array, c: jax.Array) -> jax.Array:
    return jax.lax.add(jax.lax.mul(a, b), c)


def _fmuladd(a: jax.Array, b: jax.Array, c: jax.Array) -> jax.Array:
    fmuladd = getattr(jax.lax, "fmuladd", None)  # JAX 0.12.1 and later
    if fmuladd is not None:
        return cast(jax.Array, fmuladd(a, b, c))
    return _multiply_then_add(a, b, c)


@register_native_primitive(
    jaxpr_primitive="fmuladd",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.fmuladd.html",
    onnx=[
        {"component": "Mul", "doc": "https://onnx.ai/onnx/operators/onnx__Mul.html"},
        {"component": "Add", "doc": "https://onnx.ai/onnx/operators/onnx__Add.html"},
    ],
    since="0.19.2",
    context="primitives.lax",
    component="fmuladd",
    testcases=[
        {
            "testcase": "fmuladd_broadcast",
            "callable": _fmuladd,
            "input_shapes": [(2, 3), (2, 1), (1, 3)],
            "post_check_onnx_graph": EG(["Mul:2x3 -> Add:2x3"], no_unused_inputs=True),
        }
    ],
)
class FmuladdPlugin(PrimitiveLeafPlugin):
    """Reuse the ``mul`` and ``add`` lowerings and their dtype handling."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        # JAX leaves it to the backend whether the product is rounded before
        # the addition. ONNX has no fused operator, so the product is rounded.
        closed = trace_decomposition(
            _multiply_then_add,
            [var.aval for var in eqn.invars],
            eqn.params,
        )
        for original, expanded in (
            (eqn.invars, closed.jaxpr.invars),
            (eqn.outvars, closed.jaxpr.outvars),
        ):
            if len(original) != len(expanded) or any(
                outer.aval != inner.aval for outer, inner in zip(original, expanded)
            ):
                raise ValueError("fmuladd decomposition changed its signature")
        JitPlugin().lower(ctx, eqn.replace(params={"jaxpr": closed}))
