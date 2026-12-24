# jax2onnx/plugins/jax/lax/ormqr.py

from __future__ import annotations

import jax
import numpy as np

from jax2onnx._compat.jax import JaxprEqn, Primitive
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax import _matrix_formulas
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


_ORMQR_PRIMITIVE: Primitive | None = getattr(jax.lax.linalg, "ormqr_p", None)
_ORMQR_PRIMITIVE_NAME: str = getattr(_ORMQR_PRIMITIVE, "name", "")


@register_native_primitive(
    jaxpr_primitive=_ORMQR_PRIMITIVE_NAME,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.ormqr.html",
    onnx=[
        {"component": op, "doc": f"https://onnx.ai/onnx/operators/onnx__{op}.html"}
        for op in ("Loop", "Gather", "MatMul", "Mul", "Sub", "Where")
    ],
    since="0.13.0",
    context="primitives.lax",
    component="ormqr",
    testcases=[
        {
            "testcase": "ormqr_left",
            "callable": lambda a, taus, c: jax.lax.linalg.ormqr(a, taus, c),
            "input_values": [
                np.asarray(
                    [
                        [1.0, 2.0],
                        [0.5, 4.0],
                        [-1.0, 0.3],
                    ],
                    dtype=np.float32,
                ),
                np.asarray([0.7, -0.25], dtype=np.float32),
                np.asarray(
                    [
                        [1.0, 0.0],
                        [0.0, 1.0],
                        [1.5, -0.5],
                    ],
                    dtype=np.float32,
                ),
            ],
            "post_check_onnx_graph": EG(
                [("Loop", {"counts": {"Loop": 1}})], no_unused_inputs=True
            ),
        },
        {
            "testcase": "ormqr_left_transpose",
            "callable": lambda a, taus, c: jax.lax.linalg.ormqr(
                a, taus, c, transpose=True
            ),
            "input_values": [
                np.asarray(
                    [
                        [1.0, 2.0],
                        [0.5, 4.0],
                        [-1.0, 0.3],
                    ],
                    dtype=np.float32,
                ),
                np.asarray([0.7, -0.25], dtype=np.float32),
                np.asarray(
                    [
                        [1.0, 0.0],
                        [0.0, 1.0],
                        [1.5, -0.5],
                    ],
                    dtype=np.float32,
                ),
            ],
            "post_check_onnx_graph": EG(
                [("Loop", {"counts": {"Loop": 1}})], no_unused_inputs=True
            ),
        },
        {
            "testcase": "ormqr_right",
            "callable": lambda a, taus, c: jax.lax.linalg.ormqr(a, taus, c, left=False),
            "input_values": [
                np.asarray(
                    [
                        [1.0, 2.0],
                        [0.5, 4.0],
                        [-1.0, 0.3],
                    ],
                    dtype=np.float32,
                ),
                np.asarray([0.7, -0.25], dtype=np.float32),
                np.asarray(
                    [
                        [1.0, 0.0, 1.5],
                        [0.0, 1.0, -0.5],
                    ],
                    dtype=np.float32,
                ),
            ],
            "post_check_onnx_graph": EG(
                ["Loop -> Transpose:2x3"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class OrmqrPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.linalg.ormqr``, a product with the factor ``Q``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(
            ctx,
            eqn,
            _matrix_formulas.ormqr,
            left=bool(eqn.params["left"]),
            transpose=bool(eqn.params["transpose"]),
        )
