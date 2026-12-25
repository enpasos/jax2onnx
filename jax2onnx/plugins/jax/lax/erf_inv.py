# jax2onnx/plugins/jax/lax/erf_inv.py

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
    jaxpr_primitive=jax.lax.erf_inv_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.erf_inv.html",
    onnx=[
        {"component": "Log", "doc": "https://onnx.ai/onnx/operators/onnx__Log.html"},
        {
            "component": "Sqrt",
            "doc": "https://onnx.ai/onnx/operators/onnx__Sqrt.html",
        },
        {"component": "Mul", "doc": "https://onnx.ai/onnx/operators/onnx__Mul.html"},
        {"component": "Add", "doc": "https://onnx.ai/onnx/operators/onnx__Add.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="erf_inv",
    testcases=[
        {
            "testcase": "erf_inv_midrange",
            "callable": lambda x: jax.lax.erf_inv(x),
            "input_values": [
                np.asarray([-0.9, -0.5, -0.1, 0.0, 0.2, 0.5, 0.9], dtype=np.float32)
            ],
            "rtol_f32": 1e-6,
            "rtol_f64": 1e-13,
            "atol": 0.0,
            "post_check_onnx_graph": EG(["Log:7 -> Neg:7"], no_unused_inputs=True),
        },
        {
            "testcase": "erf_inv_tails",
            "callable": lambda x: jax.lax.erf_inv(x),
            "input_values": [
                np.asarray(
                    [[-1.0, -0.9999999, -0.999], [0.99, 0.999999, 1.0]],
                    dtype=np.float32,
                )
            ],
            "rtol_f32": 1e-6,
            "rtol_f64": 1e-13,
            "atol": 0.0,
            "post_check_onnx_graph": EG(["Log:2x3 -> Neg:2x3"], no_unused_inputs=True),
        },
    ],
)
class ErfInvPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.erf_inv`` with the polynomials that XLA uses."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, _formulas.erf_inv)
