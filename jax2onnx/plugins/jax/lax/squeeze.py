# jax2onnx/plugins/jax/lax/squeeze.py

from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import stamp_shape_of_var
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax._index_utils import _const_i64
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=lax.squeeze_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.squeeze.html",
    onnx=[
        {
            "component": "Squeeze",
            "doc": "https://onnx.ai/onnx/operators/onnx__Squeeze.html",
        }
    ],
    since="0.2.0",
    context="primitives.lax",
    component="squeeze",
    testcases=[
        {
            "testcase": "squeeze_single_axis",
            "callable": lambda x: lax.squeeze(x, dimensions=(0,)),
            "input_shapes": [(1, 3, 4)],
            "expected_output_shapes": [(3, 4)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "path": "Squeeze:3x4",
                        "inputs": {1: {"const": 0.0}},
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "squeeze_all_unit_dims_default",
            "callable": lambda x: jnp.squeeze(x),
            "input_shapes": [(1, 3, 1, 4, 1)],
            "expected_output_shapes": [(3, 4)],
            "post_check_onnx_graph": EG(
                ["Squeeze:3x4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "lax_squeeze_specific_axis_0",
            "callable": lambda x: lax.squeeze(x, dimensions=(0,)),
            "input_shapes": [(1, 3)],
            "expected_output_shapes": [(3,)],
            "post_check_onnx_graph": EG(
                [{"path": "Squeeze:3", "inputs": {1: {"const": 0.0}}}],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "lax_squeeze_multiple_axes",
            "callable": lambda x: lax.squeeze(x, dimensions=(0, 2, 4)),
            "input_shapes": [(1, 3, 1, 4, 1)],
            "expected_output_shapes": [(3, 4)],
            "post_check_onnx_graph": EG(
                ["Squeeze:3x4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "lax_squeeze_no_op_empty_dims",
            "callable": lambda x: lax.squeeze(x, dimensions=()),
            "input_shapes": [(1, 3, 1)],
            "expected_output_shapes": [(1, 3, 1)],
            "post_check_onnx_graph": EG(
                [],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "lax_squeeze_problem_case_input_squeeze_only_axis_0",
            "callable": lambda x: lax.squeeze(x, dimensions=(0,)),
            "input_shapes": [(1, 201, 1, 1)],
            "expected_output_shapes": [(201, 1, 1)],
            "post_check_onnx_graph": EG(
                [{"path": "Squeeze:201x1x1", "inputs": {1: {"const": 0.0}}}],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "lax_squeeze_problem_case_input_squeeze_axes_0_2",
            "callable": lambda x: lax.squeeze(x, dimensions=(0, 2)),
            "input_shapes": [(1, 201, 1, 1)],
            "expected_output_shapes": [(201, 1)],
            "post_check_onnx_graph": EG(
                ["Squeeze:201x1"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "lax_squeeze_problem_case_input_squeeze_all_dims_explicitly",
            "callable": lambda x: lax.squeeze(x, dimensions=(0, 2, 3)),
            "input_shapes": [(1, 201, 1, 1)],
            "expected_output_shapes": [(201,)],
            "post_check_onnx_graph": EG(
                ["Squeeze:201"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class SqueezePlugin(PrimitiveLeafPlugin):
    """Lower ``lax.squeeze`` to ``Squeeze``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        (x_var,), (out_var,) = eqn.invars, eqn.outvars
        x = ctx.require_value_for_var(x_var)
        axes = _const_i64(ctx, sorted(eqn.params["dimensions"]), "squeeze_axes")
        output = ctx.allocate_value_for_var(
            out_var, name_hint=ctx.fresh_name("squeeze_out")
        )
        result = ctx.builder.op("Squeeze", [x, axes], output=output)
        stamp_shape_of_var(result, out_var)
        ctx.bind_value_for_var(out_var, result)
