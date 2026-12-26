# jax2onnx/plugins/jax/lax/abs.py

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _magnitude(z: jax.Array) -> jax.Array:
    """Absolute value of complex numbers."""
    a, b = jax.lax.abs(jax.lax.real(z)), jax.lax.abs(jax.lax.imag(z))
    larger, smaller = jax.lax.max(a, b), jax.lax.min(a, b)
    # Dividing first keeps the squares in range. Zero and infinity need no root.
    has_root = (larger > 0) & (larger < np.inf)
    ratio = jnp.where(has_root, smaller, 0) / jnp.where(has_root, larger, 1)
    return larger * jax.lax.sqrt(1 + ratio * ratio)


@register_native_primitive(
    jaxpr_primitive=jax.lax.abs_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.abs.html",
    onnx=[
        {
            "component": "Abs",
            "doc": "https://onnx.ai/onnx/operators/onnx__Abs.html",
        }
    ],
    since="0.5.0",
    context="primitives.lax",
    component="abs",
    testcases=[
        {
            "testcase": "abs",
            "callable": lambda x: jax.lax.abs(x),
            "input_shapes": [(3,)],
            "post_check_onnx_graph": EG(
                ["Abs:3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "abs_complex",
            "callable": lambda x: jax.lax.abs(x),
            "input_values": [np.array([3 + 4j, -1j, 0, 1e30 - 1e30j], np.complex64)],
            "expected_output_dtypes": [np.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                [{"path": "Sqrt:4 -> Mul:4", "counts": {"Sqrt": 1}}],
                no_unused_inputs=True,
            ),
        },
    ],
)
class AbsPlugin(PrimitiveLeafPlugin):
    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        x_var = eqn.invars[0]
        out_var = eqn.outvars[0]
        if jnp.issubdtype(x_var.aval.dtype, jnp.complexfloating):
            lower_decomposition(ctx, eqn, _magnitude)
            return

        x_val = ctx.require_value_for_var(x_var)
        out_spec = ctx.allocate_value_for_var(
            out_var, name_hint=ctx.fresh_name("abs_out")
        )

        result = ctx.builder.op("Abs", [x_val], output=out_spec)
        ctx.bind_value_for_var(out_var, result)
