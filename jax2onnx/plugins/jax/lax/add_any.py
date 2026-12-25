# jax2onnx/plugins/jax/lax/add_any.py

from __future__ import annotations

import jax

from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax.add import AddPlugin
from jax2onnx.plugins.plugin_system import register_native_primitive


@register_native_primitive(
    jaxpr_primitive="add_any",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.add.html",
    onnx=[
        {"component": "Add", "doc": "https://onnx.ai/onnx/operators/onnx__Add.html"},
    ],
    since="0.8.0",
    context="primitives.lax",
    component="add_any",
    testcases=[
        {
            "testcase": "add_any_via_jvp_on_mul",
            "callable": lambda x1, x2: jax.jvp(lambda a, b: a * b, (x1, x2), (x1, x2))[
                1
            ],
            "input_shapes": [(3,), (3,)],
            "post_check_onnx_graph": EG(
                ["Mul:3 -> Add:3"],
                no_unused_inputs=True,
            ),
        }
    ],
)
class AddAnyPlugin(AddPlugin):
    """The addition with which JAX combines derivatives.

    ONNX Runtime can fuse ``Sum``, but not ``Add``, wrongly with a ``Gemm``.
    """
