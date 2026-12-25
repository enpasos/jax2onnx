# jax2onnx/plugins/jax/lax/betainc.py

"""The regularized incomplete beta function, computed with the fraction of JAX."""

from __future__ import annotations

import jax
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_special_function
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive="regularized_incomplete_beta",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.betainc.html",
    onnx=[
        {"component": "Loop", "doc": "https://onnx.ai/onnx/operators/onnx__Loop.html"},
        {"component": "Exp", "doc": "https://onnx.ai/onnx/operators/onnx__Exp.html"},
        {"component": "Log", "doc": "https://onnx.ai/onnx/operators/onnx__Log.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="betainc",
    testcases=[
        {
            "testcase": "betainc_basic",
            "callable": lambda *args: jax.lax.betainc(*args),
            "input_values": [
                np.asarray([1.0, 2.0, 2.5, 5.0, 0.1, 9.0], dtype=np.float32),
                np.asarray([1.0, 3.0, 4.0, 2.0, 3.9, 0.2], dtype=np.float32),
                np.asarray([0.2, 0.3, 0.6, 0.8, 0.7, 0.9], dtype=np.float32),
            ],
            # The last value of JAX itself is off by 1.3e-5.
            "rtol_f32": 5e-5,
            "atol_f32": 1e-7,
            "rtol_f64": 1e-12,
            "atol_f64": 1e-15,
            "post_check_onnx_graph": EG(["Loop"], mode="any", no_unused_inputs=True),
        },
        {
            "testcase": "betainc_edge_x",
            "callable": lambda *args: jax.lax.betainc(*args),
            "input_values": [
                np.asarray([1.0, 2.0, 3.0, -1.0, 2.0], dtype=np.float32),
                np.asarray([2.0, 3.0, 4.0, 1.0, 2.0], dtype=np.float32),
                np.asarray([0.0, 1.0, 0.0, 0.5, 1.5], dtype=np.float32),
            ],
            "rtol_f32": 1e-5,
            "atol_f32": 0.0,
            "rtol_f64": 1e-12,
            "atol_f64": 0.0,
            "post_check_onnx_graph": EG(["Loop"], mode="any", no_unused_inputs=True),
        },
    ],
)
class BetaIncPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.betainc``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_special_function(ctx, eqn)
