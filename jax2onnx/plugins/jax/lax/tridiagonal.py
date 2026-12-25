# jax2onnx/plugins/jax/lax/tridiagonal.py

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
    jaxpr_primitive=jax.lax.linalg.tridiagonal_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.tridiagonal.html",
    onnx=[
        {
            "component": "Loop",
            "doc": "https://onnx.ai/onnx/operators/onnx__Loop.html",
        },
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
        {
            "component": "MatMul",
            "doc": "https://onnx.ai/onnx/operators/onnx__MatMul.html",
        },
        {
            "component": "Sqrt",
            "doc": "https://onnx.ai/onnx/operators/onnx__Sqrt.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="tridiagonal",
    testcases=[
        {
            "testcase": "tridiagonal_2x2_lower_true",
            "callable": lambda x: jax.lax.linalg.tridiagonal(x, lower=True),
            "input_values": [
                np.asarray(
                    [
                        [1.0, 7.0],
                        [3.0, 4.0],
                    ],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                ["Where:2x2 -> Loop"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "tridiagonal_2x2_lower_false",
            "callable": lambda x: jax.lax.linalg.tridiagonal(x, lower=False),
            "input_values": [
                np.asarray(
                    [
                        [2.0, -5.0],
                        [9.0, 1.0],
                    ],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                ["Slice:2x2 -> Where:2x2 -> Loop"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "tridiagonal_batch",
            "callable": lambda x: jax.lax.linalg.tridiagonal(x, lower=True),
            "input_shapes": [(2, 5, 5)],
            "post_check_onnx_graph": EG(
                ["Where:2x5x5 -> Loop"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class TridiagonalPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.linalg.tridiagonal``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(
            ctx,
            eqn,
            _matrix_formulas.tridiagonal,
            lower=eqn.params["lower"],
        )
