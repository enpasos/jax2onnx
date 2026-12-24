# jax2onnx/plugins/jax/lax/cholesky.py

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
    jaxpr_primitive=jax.lax.linalg.cholesky_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.cholesky.html",
    onnx=[
        {"component": op, "doc": f"https://onnx.ai/onnx/operators/onnx__{op}.html"}
        for op in ("Loop", "Gather", "MatMul", "Sub", "Div", "Sqrt", "Where")
    ],
    since="0.12.1",
    context="primitives.lax",
    component="cholesky",
    testcases=[
        {
            "testcase": "cholesky_spd_3x3",
            "callable": lambda x: jax.lax.linalg.cholesky(x, symmetrize_input=False),
            "input_values": [
                np.asarray(
                    [[4.0, 1.0, 2.0], [1.0, 3.0, 0.5], [2.0, 0.5, 5.0]],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(["Loop -> Where:3x3"], no_unused_inputs=True),
        },
        {
            "testcase": "cholesky_diagonal",
            "callable": lambda x: jax.lax.linalg.cholesky(x, symmetrize_input=False),
            "input_values": [np.asarray(np.diag([1.0, 4.0, 9.0]), dtype=np.float32)],
            "post_check_onnx_graph": EG(["Loop -> Where:3x3"], no_unused_inputs=True),
        },
        {
            "testcase": "cholesky_batched_2x3x3",
            "callable": lambda x: jax.lax.linalg.cholesky(x, symmetrize_input=False),
            "input_values": [
                np.asarray(
                    [
                        [[4.0, 1.0, 2.0], [1.0, 3.0, 0.5], [2.0, 0.5, 5.0]],
                        [[9.0, 0.0, 3.0], [0.0, 4.0, 1.0], [3.0, 1.0, 6.0]],
                    ],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(["Loop -> Where:2x3x3"], no_unused_inputs=True),
        },
    ],
)
class CholeskyPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.linalg.cholesky``, which returns the lower factor."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, _matrix_formulas.cholesky)
