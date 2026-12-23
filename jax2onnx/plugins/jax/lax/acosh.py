# jax2onnx/plugins/jax/lax/acosh.py


from jax2onnx._compat.jax import JaxprEqn
import jax
import numpy as np

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax import _formulas
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.acosh_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.acosh.html",
    onnx=[
        {
            "component": "Acosh",
            "doc": "https://onnx.ai/onnx/operators/onnx__Acosh.html",
        }
    ],
    since="0.12.1",
    context="primitives.lax",
    component="acosh",
    testcases=[
        {
            "testcase": "acosh",
            "callable": lambda x: jax.lax.acosh(x),
            "input_values": [np.array([1.0, 1.5, 3.0], dtype=np.float32)],
            "post_check_onnx_graph": EG(
                ["Acosh:3", "Where:3"],
                mode="any",
                no_unused_inputs=True,
            ),
        }
    ],
)
class AcoshPlugin(PrimitiveLeafPlugin):
    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        x_var = eqn.invars[0]
        out_var = eqn.outvars[0]

        if out_var.aval.dtype == np.float64:
            # ONNX Runtime has no float64 kernel for Acosh.
            lower_decomposition(ctx, eqn, _formulas.acosh)
            return

        x_val = ctx.get_value_for_var(x_var, name_hint=ctx.fresh_name("acosh_in"))
        out_spec = ctx.get_value_for_var(out_var, name_hint=ctx.fresh_name("acosh_out"))

        # Avoid reusing an already-produced value name for the Acosh output.
        if hasattr(out_spec, "producer") and out_spec.producer() is not None:
            output_name = ctx.fresh_name("acosh_out")
        else:
            output_name = out_spec.name or ctx.fresh_name("acosh_out")

        result = ctx.builder.Acosh(x_val, _outputs=[output_name])
        result.type = out_spec.type
        result.shape = out_spec.shape
        ctx.bind_value_for_var(out_var, result)
