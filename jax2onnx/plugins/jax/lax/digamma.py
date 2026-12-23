# jax2onnx/plugins/jax/lax/digamma.py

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
    jaxpr_primitive=jax.lax.digamma_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.digamma.html",
    onnx=[
        {"component": "Log", "doc": "https://onnx.ai/onnx/operators/onnx__Log.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
        {"component": "Sin", "doc": "https://onnx.ai/onnx/operators/onnx__Sin.html"},
        {"component": "Cos", "doc": "https://onnx.ai/onnx/operators/onnx__Cos.html"},
    ],
    since="0.12.1",
    context="primitives.lax",
    component="digamma",
    testcases=[
        {
            "testcase": "digamma_positive",
            "callable": lambda x: jax.lax.digamma(x),
            "input_values": [
                np.asarray([0.2, 0.5, 1.0, 2.0, 5.0, 10.0], dtype=np.float32)
            ],
            "rtol_f32": 1e-5,
            "atol_f32": 2e-6,
            "rtol_f64": 1e-12,
            "atol_f64": 1e-13,
            "post_check_onnx_graph": EG(["Log", "Where"], no_unused_inputs=True),
        },
        {
            "testcase": "digamma_mixed",
            "callable": lambda x: jax.lax.digamma(x),
            "input_values": [
                np.asarray([-15.73, -2.5, -1.5, -0.5, 0.5, 1.5], dtype=np.float32)
            ],
            "rtol_f32": 1e-5,
            "atol_f32": 2e-6,
            "rtol_f64": 1e-12,
            "atol_f64": 1e-13,
            "post_check_onnx_graph": EG(["Sin"], no_unused_inputs=True),
        },
    ],
)
class DigammaPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.digamma`` with the Lanczos approximation."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, _formulas.digamma)
