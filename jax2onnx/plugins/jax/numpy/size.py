# jax2onnx/plugins/jax/numpy/size.py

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
    jaxpr_primitive="jax.numpy.size",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.numpy.size.html",
    onnx=[
        {"component": "Shape", "doc": "https://onnx.ai/onnx/operators/onnx__Shape.html"}
    ],
    since="0.12.1",
    context="primitives.jnp",
    component="size",
    testcases=[
        {
            "testcase": "jnp_size_all",
            "callable": lambda x: jnp.asarray(jnp.size(x), dtype=jnp.int32),
            "input_shapes": [(2, 3, 4)],
            "post_check_onnx_graph": EG([], must_absent=["Shape"]),
        },
        {
            "testcase": "jnp_size_axis",
            "callable": lambda x: jnp.asarray(jnp.size(x, axis=1), dtype=jnp.int32),
            "input_shapes": [(2, 3, 4)],
            "post_check_onnx_graph": EG([], must_absent=["Shape"]),
        },
        {
            "testcase": "jnp_size_axis_tuple",
            "callable": lambda x: jnp.asarray(
                jnp.size(x, axis=(0, 2)), dtype=jnp.int32
            ),
            "input_shapes": [(2, 3, 4)],
            "post_check_onnx_graph": EG([], must_absent=["Shape"]),
        },
        {
            "testcase": "jnp_size_dynamic",
            "callable": lambda x: jnp.asarray(jnp.size(x), dtype=jnp.int32),
            "input_shapes": [("B", 12, "T")],
            "post_check_onnx_graph": EG(
                ["Shape -> Mul"],
                symbols={"B": None, "T": None},
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "jnp_size_static_use",
            "callable": lambda x: jax.vmap(
                lambda y: y.reshape(jnp.size(y)) if jnp.size(y) > 3 else y
            )(x),
            "input_shapes": [("B", 3, 4)],
            "post_check_onnx_graph": EG(["Reshape:Bx12"], symbols={"B": None}),
        },
    ],
)
class JnpSizePlugin(PrimitiveLeafPlugin):
    """Document and test ``jnp.size``, which is traced as JAX defines it.

    It returns a number, so code can compare it or use it in a shape. An ONNX
    ``Shape`` node appears where a symbolic size becomes an array.
    """

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        raise NotImplementedError("No patch binds this primitive")
