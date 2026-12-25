# jax2onnx/plugins/jax/core/debug_callback.py

from __future__ import annotations

import warnings

import jax

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _print_and_double(x: jax.Array) -> jax.Array:
    jax.debug.print("largest number: {}", x.max())
    return x * 2


class _LeftOut(PrimitiveLeafPlugin):
    """Leave out Python code that reads values and returns nothing."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        warnings.warn(
            "The exported model does not contain the calls of jax.debug, such as "
            "jax.debug.print. Its results do not depend on them.",
            UserWarning,
            stacklevel=2,
        )


@register_native_primitive(
    jaxpr_primitive="debug_callback",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.debug.callback.html",
    onnx=[],
    since="0.22.0",
    context="primitives.core",
    component="debug_callback",
    testcases=[
        {
            "testcase": "debug_callback",
            "callable": lambda x: (jax.debug.callback(lambda _: None, x), x * 2)[1],
            "input_shapes": [(3,)],
            "post_check_onnx_graph": EG(["Mul:3"], no_unused_inputs=True),
        }
    ],
)
class DebugCallbackPlugin(_LeftOut):
    """Leave out ``jax.debug.callback``."""


@register_native_primitive(
    jaxpr_primitive="debug_print",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.debug.print.html",
    onnx=[],
    since="0.22.0",
    context="primitives.core",
    component="debug_print",
    testcases=[
        {
            "testcase": "debug_print",
            "callable": _print_and_double,
            "input_shapes": [(3,)],
            "post_check_onnx_graph": EG(["Mul:3"], no_unused_inputs=True),
        }
    ],
)
class DebugPrintPlugin(_LeftOut):
    """Leave out ``jax.debug.print``, a primitive of its own in newer JAX versions."""
