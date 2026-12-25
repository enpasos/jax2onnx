# jax2onnx/plugins/jax/lax/reduce_window_max.py

from __future__ import annotations

import jax

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.lax._window_layout import lower_window_extreme
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def reduce_window_max(
    operand: jax.Array,
    *,
    window_dimensions: tuple[int, ...],
    window_strides: tuple[int, ...] | None = None,
    padding: tuple[tuple[int, int], ...] | None = None,
    base_dilation: tuple[int, ...] | None = None,
    window_dilation: tuple[int, ...] | None = None,
) -> jax.Array:
    """Bind ``lax.reduce_window_max_p`` without relying on removed lax wrappers."""

    dims = tuple(int(d) for d in window_dimensions)
    if window_strides is None:
        window_strides = (1,) * len(dims)
    if padding is None:
        padding = tuple((0, 0) for _ in dims)
    if base_dilation is None:
        base_dilation = (1,) * len(dims)
    if window_dilation is None:
        window_dilation = (1,) * len(dims)

    pad_pairs = tuple(tuple(int(p) for p in pair) for pair in padding)
    return jax.lax.reduce_window_max_p.bind(
        operand,
        window_dimensions=dims,
        window_strides=tuple(int(s) for s in window_strides),
        padding=pad_pairs,
        base_dilation=tuple(int(d) for d in base_dilation),
        window_dilation=tuple(int(d) for d in window_dilation),
    )


@register_native_primitive(
    jaxpr_primitive=jax.lax.reduce_window_max_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.reduce_window.html",
    onnx=[
        {
            "component": "MaxPool",
            "doc": "https://onnx.ai/onnx/operators/onnx__MaxPool.html",
        }
    ],
    since="0.12.2",
    context="primitives.lax",
    component="reduce_window_max",
    testcases=[
        {
            "testcase": "reduce_window_max_primitive",
            "callable": lambda x: reduce_window_max(
                x,
                window_dimensions=(2, 2),
                window_strides=(1, 1),
                padding=((0, 1), (0, 1)),
            ),
            "input_shapes": [(3, 3)],
            "post_check_onnx_graph": EG(
                ["Unsqueeze -> Unsqueeze -> MaxPool -> Squeeze"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
    ],
)
class ReduceWindowMaxPrimitivePlugin(PrimitiveLeafPlugin):
    """Lower ``lax.reduce_window_max_p`` to ONNX MaxPool."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        lower_window_extreme(ctx, eqn, minimum=False, name="reduce_window_max")
