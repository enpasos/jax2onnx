# jax2onnx/plugins/jax/lax/shift_right_arithmetic.py

from __future__ import annotations

import jax
import numpy as np
from jax2onnx._compat.jax import JaxprEqn

from jax2onnx.converter.typing_support import NativeLoweringContext
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax._shift_utils import lower_shift
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.shift_right_arithmetic_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.shift_right_arithmetic.html",
    onnx=[
        {
            "component": "BitShift",
            "doc": "https://onnx.ai/onnx/operators/onnx__BitShift.html",
        }
    ],
    since="0.12.1",
    context="primitives.lax",
    component="shift_right_arithmetic",
    testcases=[
        {
            "testcase": "shift_right_arithmetic_vec",
            "callable": lambda x, s: jax.lax.shift_right_arithmetic(x, s),
            "input_values": [
                np.array([-16, -1, 16, 31], dtype=np.int32),
                np.array([1, 2, 2, 1], dtype=np.int32),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["BitShift"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shift_right_arithmetic_scalar",
            "callable": lambda x, s: jax.lax.shift_right_arithmetic(x, s),
            "input_values": [
                np.array(-33, dtype=np.int32),
                np.array(4, dtype=np.int32),
            ],
            "expected_output_shapes": [()],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["BitShift"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shift_right_arithmetic_scalar_shift",
            "callable": lambda x, s: jax.lax.shift_right_arithmetic(x, s),
            "input_values": [
                np.array([-16, -1, 16, 31], dtype=np.int32),
                np.array(2, dtype=np.int32),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["Cast:4 -> BitwiseXor:4 -> BitShift:4 -> BitwiseXor:4 -> Cast:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shift_right_arithmetic_scalar_value",
            "callable": lambda x, s: jax.lax.shift_right_arithmetic(x, s),
            "input_values": [
                np.array(-33, dtype=np.int32),
                np.array([0, 1, 4, 31], dtype=np.int32),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["Cast -> BitwiseXor -> BitShift:4 -> BitwiseXor:4 -> Cast:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shift_right_arithmetic_int32_out_of_range",
            "callable": lambda x, s: jax.lax.shift_right_arithmetic(x, s),
            "input_values": [
                np.array([-16, 64, -1, 7], dtype=np.int32),
                np.array([31, 32, -1, -2], dtype=np.int32),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["Cast:4 -> BitwiseXor:4 -> BitShift:4 -> BitwiseXor:4 -> Cast:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shift_right_arithmetic_int8_vec",
            "callable": lambda x, s: jax.lax.shift_right_arithmetic(x, s),
            "input_values": [
                np.array([-3, 5, 127, -128], dtype=np.int8),
                np.array([1, 8, -1, 7], dtype=np.int8),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.int8],
            "post_check_onnx_graph": EG(
                ["Cast:4 -> BitwiseXor:4 -> BitShift:4 -> BitwiseXor:4 -> Cast:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shift_right_arithmetic_int16_vec",
            "callable": lambda x, s: jax.lax.shift_right_arithmetic(x, s),
            "input_values": [
                np.array([-3, 5, 32767, -32768], dtype=np.int16),
                np.array([1, 16, -1, 15], dtype=np.int16),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.int16],
            "post_check_onnx_graph": EG(
                [
                    "Cast:4 -> Cast:4 -> BitwiseXor:4 -> BitShift:4 -> BitwiseXor:4 -> Cast:4 -> Cast:4"
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shift_right_arithmetic_uint8_vec",
            "callable": lambda x, s: jax.lax.shift_right_arithmetic(x, s),
            "input_values": [
                np.array([255, 128, 127, 5], dtype=np.uint8),
                np.array([1, 9, 3, 0], dtype=np.uint8),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.uint8],
            "post_check_onnx_graph": EG(
                ["BitwiseXor:4 -> BitShift:4 -> BitwiseXor:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shift_right_arithmetic_uint16_vec",
            "callable": lambda x, s: jax.lax.shift_right_arithmetic(x, s),
            "input_values": [
                np.array([65535, 32768, 32767, 5], dtype=np.uint16),
                np.array([1, 17, 3, 0], dtype=np.uint16),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.uint16],
            "post_check_onnx_graph": EG(
                ["Cast:4 -> BitwiseXor:4 -> BitShift:4 -> BitwiseXor:4 -> Cast:4"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class ShiftRightArithmeticPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.shift_right_arithmetic`` through a logical right shift."""

    def lower(self, ctx: NativeLoweringContext, eqn: JaxprEqn) -> None:
        lower_shift(ctx, eqn, direction="RIGHT", arithmetic=True, prefix="sra")
