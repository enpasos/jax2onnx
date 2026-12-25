# jax2onnx/plugins/jax/lax/tridiagonal_solve.py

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
    jaxpr_primitive=jax.lax.linalg.tridiagonal_solve_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.tridiagonal_solve.html",
    onnx=[
        {
            "component": "Gather",
            "doc": "https://onnx.ai/onnx/operators/onnx__Gather.html",
        },
        {"component": "Div", "doc": "https://onnx.ai/onnx/operators/onnx__Div.html"},
        {"component": "Mul", "doc": "https://onnx.ai/onnx/operators/onnx__Mul.html"},
        {"component": "Sub", "doc": "https://onnx.ai/onnx/operators/onnx__Sub.html"},
        {
            "component": "Concat",
            "doc": "https://onnx.ai/onnx/operators/onnx__Concat.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="tridiagonal_solve",
    testcases=[
        {
            "testcase": "tridiagonal_solve_single_rhs",
            "callable": lambda dl, d, du, b: jax.lax.linalg.tridiagonal_solve(
                dl, d, du, b
            ),
            "input_values": [
                np.asarray([0.0, 1.0, 1.0, 1.0], dtype=np.float32),
                np.asarray([4.0, 4.0, 4.0, 4.0], dtype=np.float32),
                np.asarray([1.0, 1.0, 1.0, 0.0], dtype=np.float32),
                np.asarray([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32),
            ],
            "post_check_onnx_graph": EG(["Loop"], no_unused_inputs=True),
        },
        {
            "testcase": "tridiagonal_solve_multi_rhs",
            "callable": lambda dl, d, du, b: jax.lax.linalg.tridiagonal_solve(
                dl, d, du, b
            ),
            "input_values": [
                np.asarray([0.0, 2.0, 2.0], dtype=np.float32),
                np.asarray([5.0, 6.0, 7.0], dtype=np.float32),
                np.asarray([1.0, 1.0, 0.0], dtype=np.float32),
                np.asarray([[2.0, 1.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32),
            ],
            "post_check_onnx_graph": EG(["Concat"], no_unused_inputs=True),
        },
    ],
)
class TridiagonalSolvePlugin(PrimitiveLeafPlugin):
    """Lower ``lax.linalg.tridiagonal_solve`` with exchanges of rows."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, _matrix_formulas.tridiagonal_solve)
