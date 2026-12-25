# jax2onnx/plugins/jax/lax/hessenberg.py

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
    jaxpr_primitive=jax.lax.linalg.hessenberg_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.hessenberg.html",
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
    component="hessenberg",
    testcases=[
        {
            "testcase": "hessenberg_square_4x4",
            "callable": lambda x: jax.lax.linalg.hessenberg(x),
            "input_values": [
                np.asarray(
                    [
                        [1.0, 2.0, 3.0, -1.0],
                        [2.5, -0.5, 1.2, 0.3],
                        [0.7, 1.1, 0.8, 2.2],
                        [1.4, -1.2, 0.5, 0.6],
                    ],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                ["Loop"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "hessenberg_diagonal",
            "callable": lambda x: jax.lax.linalg.hessenberg(x),
            "input_values": [
                np.asarray(
                    np.diag([2.0, -1.0, 3.0, 4.0]),
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                ["Loop"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "hessenberg_batch",
            "callable": lambda x: jax.lax.linalg.hessenberg(x),
            "input_shapes": [("B", 5, 5)],
            "post_check_onnx_graph": EG(
                ["Loop"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class HessenbergPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.linalg.hessenberg``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, _matrix_formulas.hessenberg)
