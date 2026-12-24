# jax2onnx/plugins/jax/lax/qr.py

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
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.linalg.qr_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.qr.html",
    onnx=[
        {"component": op, "doc": f"https://onnx.ai/onnx/operators/onnx__{op}.html"}
        for op in ("Loop", "Gather", "MatMul", "Sqrt", "Mul", "Sub", "Where")
    ],
    since="0.12.1",
    context="primitives.lax",
    component="qr",
    testcases=[
        {
            "testcase": "qr_reduced_tall",
            "callable": lambda x: jax.lax.linalg.qr(
                x, pivoting=False, full_matrices=False
            ),
            "input_values": [
                np.asarray(
                    [
                        [1.0, 2.0, 3.0],
                        [2.0, -1.0, 0.5],
                        [0.5, 1.5, -2.0],
                        [3.0, 0.2, 1.0],
                    ],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                [
                    "Concat:4x7 -> Loop -> Slice:3x7 -> Slice:3x4 -> Transpose:4x3",
                    "LessOrEqual:3x3 -> Where:3x3",
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "qr_reduced_wide",
            "callable": lambda x: jax.lax.linalg.qr(
                x, pivoting=False, full_matrices=False
            ),
            "input_values": [
                np.asarray(
                    [
                        [1.0, 2.0, 3.0, 1.5],
                        [2.0, -1.0, 0.5, 2.5],
                        [0.5, 1.5, -2.0, -0.5],
                    ],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                [
                    "Concat:3x7 -> Loop -> Slice:3x3 -> Transpose:3x3",
                    "LessOrEqual:3x4 -> Where:3x4",
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "qr_full_tall",
            "callable": lambda x: jax.lax.linalg.qr(
                x, pivoting=False, full_matrices=True
            ),
            "input_values": [
                np.asarray(
                    [
                        [1.0, 2.0, 3.0],
                        [2.0, -1.0, 0.5],
                        [0.5, 1.5, -2.0],
                        [3.0, 0.2, 1.0],
                    ],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                [
                    "Concat:4x7 -> Loop -> Slice:4x4 -> Transpose:4x4",
                    "LessOrEqual:4x3 -> Where:4x3",
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "qr_full_wide",
            "callable": lambda x: jax.lax.linalg.qr(
                x, pivoting=False, full_matrices=True
            ),
            "input_values": [
                np.asarray(
                    [
                        [1.0, 2.0, 3.0, 1.5],
                        [2.0, -1.0, 0.5, 2.5],
                        [0.5, 1.5, -2.0, -0.5],
                    ],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                [
                    "Concat:3x7 -> Loop -> Slice:3x3 -> Transpose:3x3",
                    "LessOrEqual:3x4 -> Where:3x4",
                ],
                no_unused_inputs=True,
            ),
        },
    ],
)
class QrPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.linalg.qr`` with Householder reflections."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        if eqn.params["pivoting"]:
            raise NotImplementedError("qr with pivoting=True is not supported yet")
        lower_decomposition(
            ctx,
            eqn,
            _matrix_formulas.qr,
            full_matrices=bool(eqn.params["full_matrices"]),
        )
