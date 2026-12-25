# jax2onnx/plugins/jax/lax/select_and_gather_add.py

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._windows import select_and_gather_add
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _pool(x: jax.Array, name: str) -> jax.Array:
    start, reduce = (-jnp.inf, lax.max) if name == "max" else (jnp.inf, lax.min)
    return lax.reduce_window(x, start, reduce, (1, 3, 2, 1), (1, 2, 1, 1), "SAME")


@register_native_primitive(
    jaxpr_primitive="select_and_gather_add",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.reduce_window.html",
    onnx=[
        {
            "component": "ArgMax",
            "doc": "https://onnx.ai/onnx/operators/onnx__ArgMax.html",
        },
        {
            "component": "GatherElements",
            "doc": "https://onnx.ai/onnx/operators/onnx__GatherElements.html",
        },
    ],
    since="0.22.0",
    context="primitives.lax",
    component="select_and_gather_add",
    testcases=[
        {
            "testcase": "max_pool_jvp",
            "callable": lambda x: jax.jvp(lambda v: _pool(v, "max"), (x,), (x * x,))[1],
            "input_shapes": [("B", 5, 4, 2)],
        },
        {
            "testcase": "min_pool_jvp",
            "callable": lambda x: jax.jvp(lambda v: _pool(v, "min"), (x,), (x * x,))[1],
            "input_shapes": [(2, 5, 4, 2)],
        },
        {
            "testcase": "max_pool_jvp_equal_elements",
            "callable": lambda x, t: jax.jvp(lambda v: _pool(v, "max"), (x,), (t,))[1],
            "input_values": [
                np.array([1, 1, 0, 1, -np.inf, -np.inf, -np.inf, -np.inf], np.float32)
                .repeat(2)
                .reshape(1, 4, 4, 1),
                np.arange(16, dtype=np.float32).reshape(1, 4, 4, 1),
            ],
        },
    ],
)
class SelectAndGatherAddPlugin(PrimitiveLeafPlugin):
    """The derivative of ``lax.reduce_window`` with a maximum or a minimum."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_decomposition(ctx, eqn, select_and_gather_add, **eqn.params)
