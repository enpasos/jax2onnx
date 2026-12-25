# jax2onnx/plugins/flax/linen/max_pool.py

from __future__ import annotations
from typing import Any, ClassVar, Final

from flax import linen as nn

from jax2onnx._compat.jax import Primitive
from jax2onnx.plugins._post_check_onnx_graph import expect_by_precision
from jax2onnx.plugins.plugin_system import register_native_primitive
from jax2onnx.plugins.flax._pooling import FlaxMaxPoolPlugin
from jax2onnx.plugins.flax.nnx import max_pool as nnx_max_pool


EXPECT_T_MP_T: Final = nnx_max_pool.EXPECT_T_MP_T
EXPECT_T_GMP_T: Final = nnx_max_pool.EXPECT_T_GMP_T


MAX_POOL_PRIM: Final[Primitive] = Primitive("linen.max_pool")
MAX_POOL_PRIM.multiple_results = False


@register_native_primitive(
    jaxpr_primitive=MAX_POOL_PRIM.name,
    jax_doc="https://flax-linen.readthedocs.io/en/latest/api_reference/flax.linen/layers.html#flax.linen.max_pool",
    onnx=[
        {
            "component": "MaxPool",
            "doc": "https://onnx.ai/onnx/operators/onnx__MaxPool.html",
        },
        {
            "component": "GlobalMaxPool",
            "doc": "https://onnx.ai/onnx/operators/onnx__GlobalMaxPool.html",
        },
    ],
    since="0.11.0",
    context="primitives.linen",
    component="max_pool",
    testcases=[
        {
            "testcase": "max_pool",
            "callable": lambda x: nn.max_pool(
                x, window_shape=(2, 2), strides=(2, 2), padding="VALID"
            ),
            "input_shapes": [(1, 32, 32, 3)],
            "expected_output_shapes": [(1, 16, 16, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_T_MP_T,
        },
        {
            "testcase": "max_pool_same_padding",
            "callable": lambda x: nn.max_pool(
                x, window_shape=(2, 2), strides=(2, 2), padding="SAME"
            ),
            "input_shapes": [(1, 32, 32, 3)],
            "expected_output_shapes": [(1, 16, 16, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_T_MP_T,
        },
        {
            "testcase": "max_pool_basic",
            "callable": lambda x: nn.max_pool(
                x, window_shape=(2, 2), strides=(2, 2), padding="VALID"
            ),
            "input_shapes": [(1, 8, 8, 3)],
            "expected_output_shapes": [(1, 4, 4, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_T_MP_T,
        },
        {
            "testcase": "max_pool_same",
            "callable": lambda x: nn.max_pool(
                x, window_shape=(3, 3), strides=(2, 2), padding="SAME"
            ),
            "input_shapes": [("B", 10, 10, 3)],
            "expected_output_shapes": [("B", 5, 5, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_T_MP_T,
        },
        {
            "testcase": "max_pool_global_window",
            "callable": lambda x: nn.max_pool(
                x, window_shape=(8, 8), strides=(1, 1), padding="VALID"
            ),
            "input_shapes": [("B", 8, 8, 3)],
            "expected_output_shapes": [("B", 1, 1, 3)],
            "post_check_onnx_graph": expect_by_precision(EXPECT_T_GMP_T, EXPECT_T_MP_T),
        },
    ],
)
class MaxPoolPlugin(FlaxMaxPoolPlugin):
    """IR-only plugin for flax.linen.max_pool."""

    _PRIM: ClassVar[Primitive] = MAX_POOL_PRIM
    _MODULES: ClassVar[tuple[str, ...]] = ("flax.linen.pooling", "flax.linen")


@MaxPoolPlugin._PRIM.def_impl
def _impl_max_pool(x: Any, **params: Any) -> Any:
    return MaxPoolPlugin.call_original(x, **params)
