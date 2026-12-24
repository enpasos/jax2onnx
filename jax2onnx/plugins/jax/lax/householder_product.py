# jax2onnx/plugins/jax/lax/householder_product.py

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
    jaxpr_primitive=jax.lax.linalg.householder_product_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.linalg.householder_product.html",
    onnx=[
        {"component": op, "doc": f"https://onnx.ai/onnx/operators/onnx__{op}.html"}
        for op in ("Loop", "Gather", "MatMul", "Mul", "Sub", "Where")
    ],
    since="0.12.1",
    context="primitives.lax",
    component="householder_product",
    testcases=[
        {
            "testcase": "householder_product_basic",
            "callable": lambda a, taus: jax.lax.linalg.householder_product(a, taus),
            "input_values": [
                np.asarray(
                    [
                        [1.0, 2.0, 3.0],
                        [0.5, 4.0, 5.0],
                        [-1.0, 0.3, 6.0],
                        [0.2, -0.4, 1.5],
                    ],
                    dtype=np.float32,
                ),
                np.asarray([0.7, -0.25, 0.5], dtype=np.float32),
            ],
            "post_check_onnx_graph": EG(
                [("Loop", {"counts": {"Loop": 1}})], no_unused_inputs=True
            ),
        },
        {
            "testcase": "householder_product_k0",
            "callable": lambda a, taus: jax.lax.linalg.householder_product(a, taus),
            "input_values": [
                np.asarray(
                    [
                        [2.0, 1.0],
                        [0.5, 3.0],
                        [4.0, -2.0],
                    ],
                    dtype=np.float32,
                ),
                np.asarray([], dtype=np.float32),
            ],
            "post_check_onnx_graph": None,
        },
    ],
)
class HouseholderProductPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.linalg.householder_product``: the first columns of ``Q``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, _matrix_formulas.householder_product)
