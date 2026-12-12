# jax2onnx/plugins/jax/lax/shift_right_logical.py

from __future__ import annotations


import numpy as np
import onnx_ir as ir

import jax
from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol

from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._utils import cast_value_to_dtype
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive="shift_right_logical",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.shift_right_logical.html",
    onnx=[
        {
            "component": "BitShift",
            "doc": "https://onnx.ai/onnx/operators/onnx__BitShift.html",
        }
    ],
    since="0.7.2",
    context="primitives.lax",
    component="shift_right_logical",
    testcases=[
        {
            "testcase": "shift_right_logical_vec",
            "callable": lambda x, s: jax.lax.shift_right_logical(x, s),
            "input_values": [
                np.array([16, 32, 64, 128], dtype=np.uint32),
                np.array([1, 2, 3, 4], dtype=np.uint32),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.uint32],
            "post_check_onnx_graph": EG(
                ["BitShift:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shift_right_logical_scalar",
            "callable": lambda x, s: jax.lax.shift_right_logical(x, s),
            "input_values": [
                np.array(256, dtype=np.uint32),
                np.array(5, dtype=np.uint32),
            ],
            "expected_output_shapes": [()],
            "expected_output_dtypes": [np.uint32],
            "post_check_onnx_graph": EG(
                ["BitShift"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class ShiftRightLogicalPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.shift_right_logical`` to ONNX BitShift(direction="RIGHT")."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lhs_var, rhs_var = eqn.invars
        out_var = eqn.outvars[0]

        lhs_val = ctx.get_value_for_var(lhs_var, name_hint=ctx.fresh_name("srl_input"))
        rhs_val = ctx.get_value_for_var(rhs_var, name_hint=ctx.fresh_name("srl_shift"))
        out_spec = ctx.get_value_for_var(out_var, name_hint=ctx.fresh_name("srl_out"))

        if lhs_val.dtype == ir.DataType.UINT16:
            # CPU ONNX Runtime 1.31 lacks uint16 BitShift. Zero extension
            # preserves the bits of a logical right shift.
            wide = ir.DataType.UINT32
            shifted = ctx.builder.op(
                "BitShift",
                [
                    cast_value_to_dtype(ctx, lhs_val, wide, name_hint="srl_value32"),
                    cast_value_to_dtype(ctx, rhs_val, wide, name_hint="srl_shift32"),
                ],
                {"direction": "RIGHT"},
                output=ir.Value(
                    name=ctx.fresh_name("srl_wide"),
                    type=ir.TensorType(wide),
                    shape=out_spec.shape,
                ),
            )
            result = cast_value_to_dtype(
                ctx, shifted, ir.DataType.UINT16, name_hint="srl_result"
            )
            ctx.bind_value_for_var(out_var, result)
            return

        desired_name = getattr(out_spec, "name", None) or ctx.fresh_name("srl_out")
        producer = getattr(out_spec, "producer", lambda: None)
        if callable(producer) and producer() is not None:
            desired_name = ctx.fresh_name("srl_out")

        result = ctx.builder.BitShift(
            lhs_val,
            rhs_val,
            direction="RIGHT",
            _outputs=[desired_name],
        )
        if getattr(out_spec, "type", None) is not None:
            result.type = out_spec.type
        if getattr(out_spec, "shape", None) is not None:
            result.shape = out_spec.shape
        ctx.bind_value_for_var(out_var, result)
