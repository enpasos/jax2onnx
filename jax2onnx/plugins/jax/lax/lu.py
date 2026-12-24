# jax2onnx/plugins/jax/lax/lu.py

from __future__ import annotations

import jax
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax import _matrix_formulas
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
    with_requested_dtype,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.linalg.lu_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.lu.html",
    onnx=[
        {"component": op, "doc": f"https://onnx.ai/onnx/operators/onnx__{op}.html"}
        for op in ("Loop", "Abs", "ArgMax", "Where", "Div", "Mul", "Sub")
    ],
    since="0.12.1",
    context="primitives.lax",
    component="lu",
    testcases=[
        {
            "testcase": "lu_square_3x3",
            "callable": lambda x: jax.lax.linalg.lu(x),
            "input_values": [
                np.asarray(
                    [
                        [3.0, 1.0, 2.0],
                        [6.0, 3.0, 4.0],
                        [3.0, 1.0, 5.0],
                    ],
                    dtype=np.float32,
                )
            ],
            "expected_output_dtypes": [with_requested_dtype(), np.int32, np.int32],
            "post_check_onnx_graph": EG(
                ["Concat:3x4 -> Loop"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "lu_rectangular_4x3",
            "callable": lambda x: jax.lax.linalg.lu(x),
            "input_values": [
                np.asarray(
                    [
                        [2.0, 3.0, 1.0],
                        [4.0, 1.0, 2.0],
                        [1.0, 5.0, 0.5],
                        [3.0, 2.0, 4.0],
                    ],
                    dtype=np.float32,
                )
            ],
            "expected_output_dtypes": [with_requested_dtype(), np.int32, np.int32],
            "post_check_onnx_graph": EG(
                ["Concat:4x4 -> Loop"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class LuPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.linalg.lu`` with partial pivoting."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, _matrix_formulas.lu)
