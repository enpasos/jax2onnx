# jax2onnx/plugins/jax/lax/zeta.py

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
    jaxpr_primitive=jax.lax.zeta_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.zeta.html",
    onnx=[
        {"component": "Pow", "doc": "https://onnx.ai/onnx/operators/onnx__Pow.html"},
        {"component": "Add", "doc": "https://onnx.ai/onnx/operators/onnx__Add.html"},
        {"component": "Div", "doc": "https://onnx.ai/onnx/operators/onnx__Div.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="zeta",
    testcases=[
        {
            "testcase": "zeta_positive",
            "callable": lambda s, q: jax.lax.zeta(s, q),
            "input_values": [
                np.asarray([1.2, 2.0, 3.5], dtype=np.float32),
                np.asarray([0.7, 1.5, 4.0], dtype=np.float32),
            ],
            "rtol_f32": 1e-5,
            "rtol_f64": 1e-13,
            "post_check_onnx_graph": EG(["Pow", "Where"], no_unused_inputs=True),
        },
        {
            "testcase": "zeta_broadcast",
            "callable": lambda s, q: jax.lax.zeta(s, q),
            "input_values": [
                np.asarray(2.0, dtype=np.float32),
                np.asarray([0.5, 1.0, 2.0, 5.0], dtype=np.float32),
            ],
            "rtol_f32": 1e-5,
            "rtol_f64": 1e-13,
            "post_check_onnx_graph": EG(["Pow"], no_unused_inputs=True),
        },
    ],
)
class ZetaPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.zeta`` with the Euler-Maclaurin formula."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, _formulas.zeta)
