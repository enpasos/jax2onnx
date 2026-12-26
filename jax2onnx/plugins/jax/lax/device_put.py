# jax2onnx/plugins/jax/lax/device_put.py

from __future__ import annotations

import jax
from jax import lax
import jax.numpy as jnp

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax._copies import copy_values
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=jax.lax.device_put_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.device_put.html#jax.device_put",
    onnx=[
        {
            "component": "Identity",
            "doc": "https://onnx.ai/onnx/operators/onnx__Identity.html",
        }
    ],
    since="0.4.0",
    context="primitives.lax",
    component="device_put",
    testcases=[
        {
            "testcase": "device_put_array",
            "callable": lambda x: jax.device_put(x),
            "input_shapes": [(3, 4)],
            "post_check_onnx_graph": EG(
                ["Identity:3x4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "device_put_several_arrays",
            "callable": lambda x, y: jax.device_put({"sum": x + y, "y": y}),
            "input_shapes": [(3, 4), (4,)],
        },
        {
            "testcase": "device_put_complex",
            "callable": lambda x: jnp.abs(jax.device_put(lax.complex(x, 2 * x))),
            "input_shapes": [(3, 4)],
        },
        {
            "testcase": "device_put_scalar",
            "callable": lambda: jax.device_put(42),
            "input_shapes": [],
            "post_check_onnx_graph": EG(
                [
                    {
                        "path": "Identity",
                        "inputs": {0: {"const": 42.0}},
                    }
                ],
                no_unused_inputs=True,
            ),
        },
    ],
)
class DevicePutPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.device_put``, which returns its operands, to ``Identity`` nodes."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        copy_values(ctx, eqn, name="device_put")
