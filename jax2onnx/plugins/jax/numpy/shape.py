# jax2onnx/plugins/jax/numpy/shape.py

from __future__ import annotations

import jax
import jax.numpy as jnp

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive="jax.numpy.shape",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.shape.html",
    onnx=[
        {"component": "Shape", "doc": "https://onnx.ai/onnx/operators/onnx__Shape.html"}
    ],
    since="0.4.0",
    context="primitives.jnp",
    component="shape",
    testcases=[
        {
            "testcase": "shape_basic",
            "callable": lambda x: jnp.asarray(jnp.shape(x), dtype=jnp.int32),
            "input_shapes": [(2, 3, 4)],
            "post_check_onnx_graph": EG([], must_absent=["Shape"]),
        },
        {
            "testcase": "shape_dynamic",
            "callable": lambda x: jnp.asarray(jnp.shape(x), dtype=jnp.int32),
            "input_shapes": [("B", 12, "T", "T")],
            "post_check_onnx_graph": EG(
                ["Shape:4 -> Gather:1 -> Reshape -> Cast -> Expand:1 -> Concat:4"],
                symbols={"B": None, "T": None},
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "shape_static_size",
            "callable": lambda x: x.reshape(jnp.shape(x)[0], jnp.shape(x)[1] * 4),
            "input_shapes": [("B", 3, 4)],
            "post_check_onnx_graph": EG(["Reshape:Bx12"], symbols={"B": None}),
        },
        {
            "testcase": "shape_vmap_batching",
            "callable": lambda x: jax.vmap(
                lambda y: jnp.asarray(jnp.shape(y), dtype=jnp.int32)
            )(x),
            "input_shapes": [(3, 2, 4)],
        },
    ],
)
class JnpShapePlugin(PrimitiveLeafPlugin):
    """Document and test ``jnp.shape``, which is traced as JAX defines it.

    It returns a tuple of sizes, so code can use a static size as a number. An
    ONNX ``Shape`` node appears where a symbolic size becomes an array.
    """

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        raise NotImplementedError("No patch binds this primitive")
