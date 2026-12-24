# jax2onnx/plugins/jax/lax/slice.py


import jax

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)
from jax2onnx.plugins.jax.lax._slice_bounds import emit_slice


@register_native_primitive(
    jaxpr_primitive=jax.lax.slice_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.slice.html",
    onnx=[
        {
            "component": "Slice",
            "doc": "https://onnx.ai/onnx/operators/onnx__Slice.html",
        }
    ],
    since="0.1.0",
    context="primitives.lax",
    component="slice",
    testcases=[
        {
            "testcase": "slice_test1",
            "callable": lambda x: x[1:3],
            "input_shapes": [(5,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "inputs": {
                            1: {"const": 1.0},
                            2: {"const": 3.0},
                            3: {"const": 0.0},
                        },
                        "path": "Slice:2",
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "slice_3d_none_strides",
            "callable": lambda a: a[0:2, 0:1, 0:256],
            "input_shapes": [(2, 50, 256)],
            "post_check_onnx_graph": EG(
                ["Slice:2x1x256"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "slice_scan_axis_drop",
            "callable": lambda x: (
                jax.lax.scan(
                    lambda c, xt: (
                        c,
                        jax.numpy.squeeze(xt[None, ...][0:1, :, :, :], axis=0),
                    ),
                    jax.numpy.zeros(x.shape[1:], dtype=x.dtype),
                    x,
                )[1]
            ),
            "input_shapes": [(2, 3, 4, 5)],
            "post_check_onnx_graph": EG(
                ["Loop"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class SlicePlugin(PrimitiveLeafPlugin):
    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        (x_var,), (out_var,) = eqn.invars, eqn.outvars
        result = emit_slice(
            ctx,
            ctx.require_value_for_var(x_var),
            x_var.aval.shape,
            eqn.params["start_indices"],
            eqn.params["limit_indices"],
            eqn.params["strides"],
            result_shape=out_var.aval.shape,
        )
        ctx.bind_value_for_var(out_var, result)
