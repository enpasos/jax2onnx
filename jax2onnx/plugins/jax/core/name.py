# jax2onnx/plugins/jax/core/name.py

from __future__ import annotations

import jax
import jax.ad_checkpoint
import jax.numpy as jnp

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _named_hidden(x: jax.Array) -> jax.Array:
    hidden = jax.ad_checkpoint.checkpoint_name(jnp.tanh(x), "hidden")
    return hidden * 2


@register_native_primitive(
    jaxpr_primitive="name",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.ad_checkpoint.checkpoint_name.html",
    onnx=[],
    since="0.5.0",
    context="primitives.core",
    component="name",
    testcases=[
        {
            "testcase": "checkpoint_name",
            "callable": _named_hidden,
            "input_shapes": [("B", 3)],
            "post_check_onnx_graph": EG(
                ["Tanh:Bx3 -> Mul:Bx3"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        }
    ],
)
class NamePlugin(PrimitiveLeafPlugin):
    """Give a value the name from ``jax.ad_checkpoint.checkpoint_name``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        value = ctx.require_value_for_var(eqn.invars[0])
        ctx.bind_value_for_var(
            eqn.outvars[0], ctx.name_value(value, str(eqn.params["name"]))
        )
