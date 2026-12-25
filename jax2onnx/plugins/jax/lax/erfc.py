# jax2onnx/plugins/jax/lax/erfc.py

from __future__ import annotations

import jax
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax import _formulas
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.erfc_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.erfc.html",
    onnx=[
        {"component": "Erf", "doc": "https://onnx.ai/onnx/operators/onnx__Erf.html"},
        {"component": "Exp", "doc": "https://onnx.ai/onnx/operators/onnx__Exp.html"},
        {"component": "Sub", "doc": "https://onnx.ai/onnx/operators/onnx__Sub.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="erfc",
    testcases=[
        {
            "testcase": "erfc",
            "callable": lambda x: jax.lax.erfc(x),
            # 1 - Erf(x) returns zero for the largest entries.
            "input_values": [
                np.array(
                    [-30.0, -2.0, -0.5, 0.0, 0.9, 1.0, 2.0, 5.0, 9.0], dtype=np.float32
                )
            ],
            "rtol_f32": 2e-6,
            "rtol_f64": 1e-12,
            "atol": 0.0,
            "post_check_onnx_graph": EG(["Exp:9 -> Mul:9"], no_unused_inputs=True),
        }
    ],
)
class ErfcPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.erfc`` with a small relative error for large operands."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, _formulas.erfc)
