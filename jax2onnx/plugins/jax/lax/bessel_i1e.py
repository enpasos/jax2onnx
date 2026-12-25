# jax2onnx/plugins/jax/lax/bessel_i1e.py

from __future__ import annotations

import jax
import numpy as np

from jax2onnx._compat.jax import JaxprEqn, lax_special_function
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax import _formulas
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.bessel_i1e_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.bessel_i1e.html",
    onnx=[
        {"component": "Abs", "doc": "https://onnx.ai/onnx/operators/onnx__Abs.html"},
        {"component": "Sign", "doc": "https://onnx.ai/onnx/operators/onnx__Sign.html"},
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.12.1",
    context="primitives.lax",
    component="bessel_i1e",
    testcases=[
        {
            "testcase": "bessel_i1e_basic",
            "callable": lambda x: jax.lax.bessel_i1e(x),
            "input_values": [
                np.asarray([-10.0, -3.0, -1.0, 0.0, 1.0, 3.0, 10.0], dtype=np.float32)
            ],
            "post_check_onnx_graph": EG(["Abs", "Where"], no_unused_inputs=True),
        }
    ],
)
class BesselI1ePlugin(PrimitiveLeafPlugin):
    """Lower ``lax.bessel_i1e`` with the algorithm of JAX, or of the Cephes library."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        # JAX before 0.12 leaves the function to the compiler.
        implementation = lax_special_function(eqn.primitive.name)
        lower_decomposition(ctx, eqn, implementation or _formulas.bessel_i1e)
