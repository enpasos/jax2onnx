# jax2onnx/plugins/jax/lax/reduce_window.py

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._reducers import (
    MONOIDS,
    array_reducer,
    identity,
    monoid_name,
    starts_with_identity,
)
from jax2onnx.plugins.jax.lax._window_layout import lower_window_extreme
from jax2onnx.plugins.jax.lax._windows import fold_windows
from jax2onnx.plugins.jax.lax.reduce_window_sum import ReduceWindowSumPlugin
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive=lax.reduce_window_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.reduce_window.html",
    onnx=[
        {
            "component": "Conv",
            "doc": "https://onnx.ai/onnx/operators/onnx__Conv.html",
        },
        {
            "component": "MaxPool",
            "doc": "https://onnx.ai/onnx/operators/onnx__MaxPool.html",
        },
        {"component": "Neg", "doc": "https://onnx.ai/onnx/operators/onnx__Neg.html"},
    ],
    since="0.12.1",
    context="primitives.lax",
    component="reduce_window",
    testcases=[
        {
            "testcase": "reduce_window_add_lambda",
            "callable": lambda x: jax.lax.reduce_window(
                x,
                0.0,
                lambda a, b: a + b,
                window_dimensions=(2, 2),
                window_strides=(1, 1),
                padding=((0, 1), (0, 1)),
            ),
            "input_shapes": [(3, 3)],
            "post_check_onnx_graph": EG(
                ["Unsqueeze -> Unsqueeze -> Conv -> Squeeze"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "reduce_window_max_lambda",
            "callable": lambda x: jax.lax.reduce_window(
                x,
                -jnp.inf,
                lambda a, b: jnp.maximum(a, b),
                window_dimensions=(2, 2),
                window_strides=(1, 1),
                padding=((0, 1), (0, 1)),
            ),
            "input_values": [
                np.asarray(
                    [[1.0, -2.0, 3.0], [0.5, 4.0, -1.0], [-3.0, 2.0, 0.0]],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                ["Unsqueeze -> Unsqueeze -> MaxPool -> Squeeze"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "reduce_window_min_lambda_stride",
            "callable": lambda x: jax.lax.reduce_window(
                x,
                jnp.inf,
                lambda a, b: jnp.minimum(a, b),
                window_dimensions=(2, 2),
                window_strides=(2, 1),
                padding=((0, 1), (1, 0)),
            ),
            "input_values": [
                np.asarray(
                    [[1.0, -2.0, 3.0], [0.5, 4.0, -1.0], [-3.0, 2.0, 0.0]],
                    dtype=np.float32,
                )
            ],
            "post_check_onnx_graph": EG(
                ["Unsqueeze -> Unsqueeze -> Neg -> MaxPool -> Neg -> Squeeze"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "reduce_window_with_start_value",
            "callable": lambda x: lax.reduce_window(
                x, 2.0, lax.add, (1, 2), (1, 2), "VALID"
            ),
            "input_shapes": [(3, 8)],
            "run_only_f32_variant": True,
        },
        {
            "testcase": "reduce_window_with_own_function",
            "callable": lambda x: lax.reduce_window(
                x, -np.inf, jnp.logaddexp, (1, 3), (1, 2), "SAME"
            ),
            "input_shapes": [("B", 8)],
            "post_check_onnx_graph": EG(["Loop"], symbols={"B": None}),
        },
    ],
)
class ReduceWindowPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.reduce_window`` to pooling operators or to a loop."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        geometry = {
            name: tuple(eqn.params[name])
            for name in (
                "window_dimensions",
                "window_strides",
                "padding",
                "base_dilation",
                "window_dilation",
            )
        }
        name = monoid_name(eqn)
        if eqn.invars[0].aval.dtype == np.bool_:
            name = {"or": "max", "and": "min"}.get(str(name), name)
        if name not in {"add", "max", "min"}:
            lower_decomposition(
                ctx, eqn, fold_windows, reducer=array_reducer(eqn), **geometry
            )
        elif not starts_with_identity(name, eqn):
            lower_decomposition(ctx, eqn, _reduce_windows, name=name, **geometry)
        elif name == "add":
            # The start value is zero, which ``lax.reduce_window_sum`` does not take.
            ReduceWindowSumPlugin().lower(ctx, eqn.replace(invars=eqn.invars[:1]))
        else:
            lower_window_extreme(ctx, eqn, minimum=name == "min", name="reduce_window")


def _reduce_windows(
    x: jax.Array, start: jax.Array, *, name: str, **geometry: Any
) -> jax.Array:
    """Reduce the windows, then combine every result with ``start``."""
    combine: Callable[[Any, Any], jax.Array] = MONOIDS[name]
    result = lax.reduce_window(x, identity(name, x.dtype), combine, **geometry)
    return combine(result, start)
