# jax2onnx/plugins/jax/lax/shift_left.py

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
    jaxpr_primitive=jax.lax.shift_left_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.shift_left.html",
    onnx=[
        {
            "component": "BitShift",
            "doc": "https://onnx.ai/onnx/operators/onnx__BitShift.html",
        }
    ],
    since="0.12.1",
    context="primitives.lax",
    component="shift_left",
    testcases=[
        {
            "testcase": "shift_left_vec",
            "callable": lambda x, s: jax.lax.shift_left(x, s),
            "input_values": [
                np.array([1, 2, 3, 4], dtype=np.uint32),
                np.array([1, 2, 3, 4], dtype=np.uint32),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.uint32],
            "post_check_onnx_graph": EG(
                ["BitShift:4 -> Mul:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shift_left_scalar",
            "callable": lambda x, s: jax.lax.shift_left(x, s),
            "input_values": [
                np.array(3, dtype=np.uint32),
                np.array(5, dtype=np.uint32),
            ],
            "expected_output_shapes": [()],
            "expected_output_dtypes": [np.uint32],
            "post_check_onnx_graph": EG(
                ["BitShift -> Mul"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shift_left_int32_vec",
            "callable": lambda x, s: jax.lax.shift_left(x, s),
            "input_values": [
                np.array([-16, 64, -1, 7], dtype=np.int32),
                np.array([1, 2, 3, 0], dtype=np.int32),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["Cast:4 -> BitShift:4 -> Mul:4 -> Cast:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shift_left_int32_out_of_range",
            "callable": lambda x, s: jax.lax.shift_left(x, s),
            "input_values": [
                np.array([-16, 64, -1, 7], dtype=np.int32),
                np.array([31, 32, 40, -1], dtype=np.int32),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["Cast:4 -> BitShift:4 -> Mul:4 -> Cast:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shift_left_int8_vec",
            "callable": lambda x, s: jax.lax.shift_left(x, s),
            "input_values": [
                np.array([-3, 5, 127, -128], dtype=np.int8),
                np.array([1, 2, 1, 0], dtype=np.int8),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.int8],
            "post_check_onnx_graph": EG(
                ["Cast:4 -> BitShift:4 -> Mul:4 -> Cast:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shift_left_int16_vec",
            "callable": lambda x, s: jax.lax.shift_left(x, s),
            "input_values": [
                np.array([-3, 5, 32767, -32768], dtype=np.int16),
                np.array([1, 4, 1, 15], dtype=np.int16),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.int16],
            "post_check_onnx_graph": EG(
                ["Cast:4 -> Cast:4 -> BitShift:4 -> Mul:4 -> Cast:4 -> Cast:4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shift_left_uint16_vec",
            "callable": lambda x, s: jax.lax.shift_left(x, s),
            "input_values": [
                np.array([3, 5, 65535, 1], dtype=np.uint16),
                np.array([1, 4, 1, 15], dtype=np.uint16),
            ],
            "expected_output_shapes": [(4,)],
            "expected_output_dtypes": [np.uint16],
            "post_check_onnx_graph": EG(
                ["Cast:4 -> BitShift:4 -> Mul:4 -> Cast:4"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class ShiftLeftPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.shift_left`` to ONNX ``BitShift(direction='LEFT')``."""

    def lower(self, ctx: NativeLoweringContext, eqn: JaxprEqn) -> None:
        lower_shift(ctx, eqn, direction="LEFT", prefix="shl")
