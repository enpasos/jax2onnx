# jax2onnx/plugins/jax/lax/select_and_scatter_add.py

from __future__ import annotations

import jax
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._windows import select_and_scatter_add
from jax2onnx.plugins.jax.lax.select_and_gather_add import _pool
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive="select_and_scatter_add",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.reduce_window.html",
    onnx=[
        {
            "component": "ArgMax",
            "doc": "https://onnx.ai/onnx/operators/onnx__ArgMax.html",
        },
        {
            "component": "ScatterND",
            "doc": "https://onnx.ai/onnx/operators/onnx__ScatterND.html",
        },
    ],
    since="0.22.0",
    context="primitives.lax",
    component="select_and_scatter_add",
    testcases=[
        {
            "testcase": "max_pool_gradient",
            "callable": jax.grad(lambda x: (_pool(x, "max") ** 2).sum()),
            "input_shapes": [("B", 5, 4, 2)],
        },
        {
            "testcase": "min_pool_gradient",
            "callable": jax.grad(lambda x: (_pool(x, "min") ** 2).sum()),
            "input_shapes": [(2, 5, 4, 2)],
        },
        {
            "testcase": "max_pool_gradient_equal_elements",
            "callable": jax.grad(lambda x: _pool(x, "max").sum()),
            "input_values": [
                np.array([1, 1, 0, 1, -np.inf, -np.inf, -np.inf, -np.inf], np.float32)
                .repeat(2)
                .reshape(1, 4, 4, 1)
            ],
        },
    ],
)
class SelectAndScatterAddPlugin(PrimitiveLeafPlugin):
    """The gradient of ``lax.reduce_window`` with a maximum or a minimum."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, select_and_scatter_add, **eqn.params)
