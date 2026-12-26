# jax2onnx/plugins/jax/lax/copy.py

from __future__ import annotations

from jax import lax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax._copies import copy_values
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
    with_requested_dtype,
)


@register_native_primitive(
    jaxpr_primitive=lax.copy_p.name,
    jax_doc=(
        "Handles the JAX primitive lax.copy_p. The public API `jax.lax.copy` "
        "is deprecated, but the primitive still appears in transformed jaxprs."
    ),
    onnx=[
        {
            "component": "Identity",
            "doc": "https://onnx.ai/onnx/operators/onnx__Identity.html",
        }
    ],
    since="0.13.0",
    context="primitives.lax",
    component="copy",
    testcases=[
        {
            "testcase": "copy_float32_array",
            "callable": lambda x: lax.copy_p.bind(x),
            "input_shapes": [(2, 3)],
            "input_dtypes": [np.float32],
            "expected_output_shapes": [(2, 3)],
            "expected_output_dtypes": [with_requested_dtype()],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                ["Identity:2x3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "copy_complex",
            "callable": lambda x: jnp.abs(jnp.array(lax.complex(x, 2 * x), copy=True)),
            "input_shapes": [(2, 3)],
        },
        {
            "testcase": "copy_int64_scalar",
            "callable": lambda x: lax.copy_p.bind(x),
            "input_values": [np.array(10, dtype=np.int64)],
            "expected_output_shapes": [()],
            "expected_output_dtypes": [np.int64],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": EG(
                ["Identity"],
                no_unused_inputs=True,
            ),
        },
    ],
)
class CopyPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.copy_p`` to an ``Identity`` node."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        copy_values(ctx, eqn, name="copy")
