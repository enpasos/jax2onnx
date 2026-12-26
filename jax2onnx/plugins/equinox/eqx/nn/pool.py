# jax2onnx/plugins/equinox/eqx/nn/pool.py

from __future__ import annotations

from typing import Any, ClassVar, Final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import Primitive
from jax2onnx.plugins._pooling import is_number
from jax2onnx.plugins._post_check_onnx_graph import expect_graph
from jax2onnx.plugins.equinox.eqx.nn._pooling import EquinoxPoolPlugin
from jax2onnx.plugins.plugin_system import register_native_primitive

_EQX_POOL_MAX_2D: Final[eqx.nn.Pool] = eqx.nn.Pool(
    init=-jnp.inf,
    operation=jax.lax.max,
    num_spatial_dims=2,
    kernel_size=(2, 2),
    stride=(2, 2),
    padding=0,
)


@register_native_primitive(
    jaxpr_primitive="eqx.nn.pool",
    jax_doc="https://docs.kidger.site/equinox/api/nn/pooling/#equinox.nn.Pool",
    onnx=[
        {
            "component": "MaxPool",
            "doc": "https://onnx.ai/onnx/operators/onnx__MaxPool.html",
        }
    ],
    since="0.12.2",
    context="primitives.eqx",
    component="pool",
    testcases=[
        {
            "testcase": "eqx_pool_max2d_basic",
            "callable": _EQX_POOL_MAX_2D,
            "input_shapes": [(3, 8, 8)],
            "expected_output_shapes": [(3, 4, 4)],
            "post_check_onnx_graph": expect_graph(
                ["Unsqueeze:1x3x8x8 -> MaxPool:1x3x4x4 -> Squeeze:3x4x4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "eqx_pool_max2d_batched",
            "callable": lambda x, _mod=_EQX_POOL_MAX_2D: jax.vmap(_mod)(x),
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
class PoolPlugin(EquinoxPoolPlugin):
    """IR-only plugin for ``equinox.nn.Pool`` with a maximum."""

    _PRIM: ClassVar[Primitive] = Primitive("eqx.nn.pool")
    _LAYERS: ClassVar[tuple[str, ...]] = ("Pool",)

    @classmethod
    def _accepts(cls, layer: eqx.nn.Pool, x: Any) -> bool:
        return (
            super()._accepts(layer, x)
            and layer.operation is jax.lax.max
            and is_number(layer.init, -np.inf)
        )


PoolPlugin.define_rules()
