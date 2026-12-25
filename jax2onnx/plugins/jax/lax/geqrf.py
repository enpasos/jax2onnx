# jax2onnx/plugins/jax/lax/geqrf.py

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax import _matrix_formulas
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)

_MATRIX: np.ndarray = np.asarray(
    [[1.0, 2.0, 3.0], [2.0, -1.0, 0.5], [0.5, 1.5, -2.0]], dtype=np.float32
)


@register_native_primitive(
    jaxpr_primitive="geqrf",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.linalg.qr.html",
    onnx=[
        {"component": op, "doc": f"https://onnx.ai/onnx/operators/onnx__{op}.html"}
        for op in ("Loop", "Gather", "MatMul", "Sqrt", "Mul", "Sub", "Where")
    ],
    since="0.22.0",
    context="primitives.lax",
    component="geqrf",
    testcases=[
        {
            "testcase": "qr_raw",
            "callable": lambda x: jnp.linalg.qr(x, mode="raw"),
            "input_values": [_MATRIX],
            "post_check_onnx_graph": EG(
                [("Loop", {"counts": {"Loop": 1}})], no_unused_inputs=True
            ),
        },
        {
            "testcase": "slogdet_with_qr",
            "callable": lambda x: jnp.linalg.slogdet(x, method="qr"),
            "input_values": [_MATRIX],
            "post_check_onnx_graph": EG(
                [("Loop", {"counts": {"Loop": 1}})], no_unused_inputs=True
            ),
        },
    ],
)
class GeqrfPlugin(PrimitiveLeafPlugin):
    """Lower the QR factorization that keeps ``Q`` as reflections."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        _matrix_formulas.lower_formula(ctx, eqn, _matrix_formulas.geqrf)
