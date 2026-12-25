# jax2onnx/plugins/equinox/eqx/nn/max_pool.py

from __future__ import annotations

from typing import ClassVar, Final

import equinox as eqx
import jax

from jax2onnx._compat.jax import Primitive
from jax2onnx.plugins._post_check_onnx_graph import expect_graph
from jax2onnx.plugins.equinox.eqx.nn._pooling import EquinoxPoolPlugin
from jax2onnx.plugins.plugin_system import register_native_primitive

_EQX_MAX_POOL_2D: Final[eqx.nn.MaxPool2d] = eqx.nn.MaxPool2d(
    kernel_size=(2, 2), stride=(2, 2), padding=0
)


@register_native_primitive(
    jaxpr_primitive="eqx.nn.max_pool",
    jax_doc="https://docs.kidger.site/equinox/api/nn/pooling/#equinox.nn.MaxPool2d",
    onnx=[
        {
            "component": "MaxPool",
            "doc": "https://onnx.ai/onnx/operators/onnx__MaxPool.html",
        }
    ],
    since="0.12.2",
    context="primitives.eqx",
    component="max_pool",
    testcases=[
        {
            "testcase": "eqx_max_pool2d_basic",
            "callable": _EQX_MAX_POOL_2D,
            "input_shapes": [(3, 8, 8)],
            "expected_output_shapes": [(3, 4, 4)],
            "post_check_onnx_graph": expect_graph(
                ["Unsqueeze:1x3x8x8 -> MaxPool:1x3x4x4 -> Squeeze:3x4x4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "eqx_max_pool2d_batched",
            "callable": lambda x, _mod=_EQX_MAX_POOL_2D: jax.vmap(_mod)(x),
            "input_shapes": [("B", 3, 8, 8)],
            "expected_output_shapes": [("B", 3, 4, 4)],
            "post_check_onnx_graph": expect_graph(
                ["MaxPool:Bx3x4x4"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
    ],
)
class MaxPoolPlugin(EquinoxPoolPlugin):
    """IR-only plugin for ``equinox.nn.MaxPool1d``, ``MaxPool2d`` and ``MaxPool3d``."""

    _PRIM: ClassVar[Primitive] = Primitive("eqx.nn.max_pool")
    _LAYERS: ClassVar[tuple[str, ...]] = ("MaxPool1d", "MaxPool2d", "MaxPool3d")


MaxPoolPlugin.define_rules()
