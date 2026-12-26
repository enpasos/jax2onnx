# jax2onnx/plugins/equinox/eqx/nn/avg_pool.py

from __future__ import annotations

from typing import ClassVar, Final

import equinox as eqx
import jax

from jax2onnx._compat.jax import Primitive
from jax2onnx.plugins._post_check_onnx_graph import expect_graph
from jax2onnx.plugins.equinox.eqx.nn._pooling import EquinoxPoolPlugin
from jax2onnx.plugins.plugin_system import register_native_primitive

_EQX_AVG_POOL_2D: Final[eqx.nn.AvgPool2d] = eqx.nn.AvgPool2d(
    kernel_size=(2, 2), stride=(2, 2), padding=0
)


@register_native_primitive(
    jaxpr_primitive="eqx.nn.avg_pool",
    jax_doc="https://docs.kidger.site/equinox/api/nn/pooling/#equinox.nn.AvgPool2d",
    onnx=[
        {
            "component": "AveragePool",
            "doc": "https://onnx.ai/onnx/operators/onnx__AveragePool.html",
        }
    ],
    since="0.12.2",
    context="primitives.eqx",
    component="avg_pool",
    testcases=[
        {
            "testcase": "eqx_avg_pool2d_basic",
            "callable": _EQX_AVG_POOL_2D,
            "input_shapes": [(3, 8, 8)],
            "expected_output_shapes": [(3, 4, 4)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": expect_graph(
                ["Unsqueeze:1x3x8x8 -> AveragePool:1x3x4x4 -> Squeeze:3x4x4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "eqx_avg_pool2d_batched",
            "callable": lambda x, _mod=_EQX_AVG_POOL_2D: jax.vmap(_mod)(x),
            "input_shapes": [("B", 3, 8, 8)],
            "expected_output_shapes": [("B", 3, 4, 4)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": expect_graph(
                ["AveragePool:Bx3x4x4"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
    ],
)
class AvgPoolPlugin(EquinoxPoolPlugin):
    """IR-only plugin for ``equinox.nn.AvgPool1d``, ``AvgPool2d`` and ``AvgPool3d``."""

    _PRIM: ClassVar[Primitive] = Primitive("eqx.nn.avg_pool")
    _LAYERS: ClassVar[tuple[str, ...]] = ("AvgPool1d", "AvgPool2d", "AvgPool3d")
    _AVERAGES: ClassVar[bool] = True


AvgPoolPlugin.define_rules()
