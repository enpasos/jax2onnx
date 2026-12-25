# jax2onnx/plugins/jax/lax/polygamma.py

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
    jaxpr_primitive=jax.lax.polygamma_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.polygamma.html",
    onnx=[
        {
            "component": "Floor",
            "doc": "https://onnx.ai/onnx/operators/onnx__Floor.html",
        },
        {"component": "Pow", "doc": "https://onnx.ai/onnx/operators/onnx__Pow.html"},
        {"component": "Exp", "doc": "https://onnx.ai/onnx/operators/onnx__Exp.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="polygamma",
    testcases=[
        {
            "testcase": "polygamma_orders",
            "callable": lambda n, x: jax.lax.polygamma(n, x),
            "input_values": [
                np.asarray([1.0, 2.0, 3.0, 0.5], dtype=np.float32),
                np.asarray([0.5, 1.5, 3.0, 1.0], dtype=np.float32),
            ],
            "rtol_f32": 1e-5,
            "atol_f32": 1e-6,
            "rtol_f64": 1e-9,
            "atol_f64": 1e-9,
            "post_check_onnx_graph": EG(["Pow", "Where"], no_unused_inputs=True),
        },
        {
            "testcase": "polygamma_zero_order",
            "callable": lambda n, x: jax.lax.polygamma(n, x),
            "input_values": [
                np.asarray([0.0, 0.0, 0.0], dtype=np.float32),
                np.asarray([0.5, 1.0, -2.5], dtype=np.float32),
            ],
            "rtol_f32": 1e-5,
            "atol_f32": 1e-6,
            "rtol_f64": 1e-9,
            "atol_f64": 1e-9,
            "post_check_onnx_graph": EG(["Log", "Where"], no_unused_inputs=True),
        },
    ],
)
class PolyGammaPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.polygamma`` through ``digamma``, ``lgamma`` and ``zeta``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, _formulas.polygamma)
