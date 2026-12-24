# jax2onnx/plugins/jax/lax/triangular_solve.py

from __future__ import annotations

import jax
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax import _matrix_formulas
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _needs_transpose(transpose_a: object) -> bool:
    if isinstance(transpose_a, bool):
        return transpose_a
    name = str(getattr(transpose_a, "name", "")).upper()
    if name in {"TRANSPOSE", "ADJOINT"}:
        return True
    if isinstance(transpose_a, (int, np.integer)):
        return int(transpose_a) != 0
    return False


@register_native_primitive(
    jaxpr_primitive=jax.lax.linalg.triangular_solve_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.triangular_solve.html",
    onnx=[
        {"component": op, "doc": f"https://onnx.ai/onnx/operators/onnx__{op}.html"}
        for op in ("Loop", "Gather", "MatMul", "Sub", "Div", "Where")
    ],
    since="0.12.1",
    context="primitives.lax",
    component="triangular_solve",
    testcases=[
        {
            "testcase": "triangular_solve_left_basic",
            "callable": lambda a, b: jax.lax.linalg.triangular_solve(
                a, b, left_side=True, lower=True
            ),
            "input_values": [
                np.array([[2.0, 0.0], [1.0, 3.0]], dtype=np.float32),
                np.array([[2.0, 4.0, 6.0], [3.0, 6.0, 9.0]], dtype=np.float32),
            ],
        },
        {
            "testcase": "triangular_solve_batched_unit_diag",
            "callable": lambda a, b: jax.lax.linalg.triangular_solve(
                a, b, left_side=True, lower=True, unit_diagonal=True
            ),
            "input_shapes": [(1, 1, 2, 2), (1, 1, 2, 2)],
            "run_only_f32_variant": True,
        },
    ],
)
class TriangularSolvePlugin(PrimitiveLeafPlugin):
    """Lower ``lax.linalg.triangular_solve`` by substitution."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        params = eqn.params
        lower_decomposition(
            ctx,
            eqn,
            _matrix_formulas.triangular_solve,
            left_side=bool(params["left_side"]),
            lower=bool(params["lower"]),
            transpose_a=_needs_transpose(params["transpose_a"]),
            conjugate_a=bool(params["conjugate_a"]),
            unit_diagonal=bool(params["unit_diagonal"]),
        )
