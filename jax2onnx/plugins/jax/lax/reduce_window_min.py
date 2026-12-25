# jax2onnx/plugins/jax/lax/reduce_window_min.py

from __future__ import annotations

import jax
import jax.numpy as jnp

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax._window_layout import lower_window_extreme
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.reduce_window_min_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.reduce_window.html",
    onnx=[
        {
            "component": "MaxPool",
            "doc": "https://onnx.ai/onnx/operators/onnx__MaxPool.html",
        },
        {
            "component": "Neg",
            "doc": "https://onnx.ai/onnx/operators/onnx__Neg.html",
        },
    ],
    since="0.19.1",
    context="primitives.lax",
    component="reduce_window_min",
    testcases=[
        {
            # lax.min with its identity reaches the converter as
            # reduce_window_min rather than the generic reduce_window.
            "testcase": "reduce_window_min_primitive",
            "callable": lambda x: jax.lax.reduce_window(
                x, jnp.inf, jax.lax.min, (2, 2), (1, 1), ((0, 1), (0, 1))
            ),
            "input_shapes": [(3, 3)],
            "post_check_onnx_graph": EG(
                ["Unsqueeze -> Unsqueeze -> Neg -> MaxPool -> Neg -> Squeeze"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "reduce_window_min_stride_dilation",
            "callable": lambda x: jax.lax.reduce_window(
                x,
                jnp.inf,
                jax.lax.min,
                (2, 2),
                (2, 1),
                "VALID",
                window_dilation=(1, 2),
            ),
            "input_shapes": [(6, 7)],
            "post_check_onnx_graph": EG(
                ["Unsqueeze -> Unsqueeze -> Neg -> MaxPool -> Neg -> Squeeze:3x5"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class ReduceWindowMinPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.reduce_window_min_p`` as ``-MaxPool(-x)``."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_window_extreme(ctx, eqn, minimum=True, name="reduce_window_min")
