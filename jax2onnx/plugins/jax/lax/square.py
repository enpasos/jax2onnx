# jax2onnx/plugins/jax/lax/square.py

from jax2onnx._compat.jax import JaxprEqn
import jax

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.square_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.square.html",
    onnx=[
        {
            "component": "Mul",
            "doc": "https://onnx.ai/onnx/operators/onnx__Mul.html",
        }
    ],
    since="0.2.0",
    context="primitives.lax",
    component="square",
    testcases=[
        {
            "testcase": "square",
            "callable": lambda x: jax.lax.square(x),
            "input_shapes": [(3,)],
            "post_check_onnx_graph": EG(
                ["Mul:3"],
                no_unused_inputs=True,
            ),
        }
    ],
)
class SquarePlugin(PrimitiveLeafPlugin):
    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        x = ctx.require_value_for_var(eqn.invars[0])
        output = ctx.allocate_value_for_var(
            eqn.outvars[0], name_hint=ctx.fresh_name("square_out")
        )
        result = ctx.builder.op("Mul", [x, x], output=output)
        ctx.bind_value_for_var(eqn.outvars[0], result)
