# jax2onnx/plugins/flax/linen/avg_pool.py

from __future__ import annotations
from typing import Any, ClassVar, Final

from flax import linen as nn

from jax2onnx._compat.jax import Primitive
from jax2onnx.plugins.plugin_system import register_native_primitive
from jax2onnx.plugins.flax._pooling import FlaxAveragePoolPlugin
from jax2onnx.plugins.flax.nnx import avg_pool as nnx_avg_pool


EXPECT_32_TO_16: Final = nnx_avg_pool.EXPECT_32_TO_16
EXPECT_8_TO_7: Final = nnx_avg_pool.EXPECT_8_TO_7
EXPECT_10_TO_4: Final = nnx_avg_pool.EXPECT_10_TO_4
EXPECT_8_TO_4: Final = nnx_avg_pool.EXPECT_8_TO_4
EXPECT_8_TO_1_GLOBAL: Final = nnx_avg_pool.EXPECT_8_TO_1_GLOBAL


@register_native_primitive(
    jaxpr_primitive="linen.avg_pool",
    jax_doc="https://flax.readthedocs.io/en/latest/api_reference/flax.linen/layers.html#flax.linen.avg_pool",
    onnx=[
        {
            "component": "AveragePool",
            "doc": "https://onnx.ai/onnx/operators/onnx__AveragePool.html",
        },
        {
            "component": "GlobalAveragePool",
            "doc": "https://onnx.ai/onnx/operators/onnx__GlobalAveragePool.html",
        },
        {
            "component": "Transpose",
            "doc": "https://onnx.ai/onnx/operators/onnx__Transpose.html",
        },
    ],
    since="0.11.0",
    context="primitives.linen",
    component="avg_pool",
    testcases=[
        {
            "testcase": "avg_pool",
            "callable": lambda x: nn.avg_pool(
                x, window_shape=(2, 2), strides=(2, 2), padding="VALID"
            ),
            "input_shapes": [("B", 32, 32, 3)],
            "expected_output_shapes": [("B", 16, 16, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_32_TO_16,
        },
        {
            "testcase": "avg_pool_same_padding",
            "callable": lambda x: nn.avg_pool(
                x, window_shape=(2, 2), strides=(2, 2), padding="SAME"
            ),
            "input_shapes": [("B", 32, 32, 3)],
            "expected_output_shapes": [("B", 16, 16, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_32_TO_16,
        },
        {
            "testcase": "avg_pool_default_padding",
            "callable": lambda x: nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2)),
            "input_shapes": [("B", 32, 32, 3)],
            "expected_output_shapes": [("B", 16, 16, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_32_TO_16,
        },
        {
            "testcase": "avg_pool_stride1",
            "callable": lambda x: nn.avg_pool(
                x, window_shape=(2, 2), strides=(1, 1), padding="VALID"
            ),
            "input_shapes": [("B", 8, 8, 3)],
            "expected_output_shapes": [("B", 7, 7, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_8_TO_7,
        },
        {
            "testcase": "avg_pool_win3x3_stride2",
            "callable": lambda x: nn.avg_pool(
                x, window_shape=(3, 3), strides=(2, 2), padding="VALID"
            ),
            "input_shapes": [("B", 10, 10, 1)],
            "expected_output_shapes": [("B", 4, 4, 1)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_10_TO_4,
        },
        {
            "testcase": "avg_pool_stride_none",
            "callable": lambda x: nn.avg_pool(
                x, window_shape=(2, 2), strides=None, padding="VALID"
            ),
            "input_shapes": [("B", 8, 8, 3)],
            "expected_output_shapes": [("B", 7, 7, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_8_TO_7,
        },
        {
            "testcase": "avg_pool_count_include_pad_false",
            "callable": lambda x: nn.avg_pool(
                x,
                window_shape=(2, 2),
                strides=(2, 2),
                padding="SAME",
                count_include_pad=False,
            ),
            "input_shapes": [("B", 8, 8, 3)],
            "expected_output_shapes": [("B", 4, 4, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_8_TO_4,
        },
        {
            "testcase": "avg_pool_global_window",
            "callable": lambda x: nn.avg_pool(
                x, window_shape=(8, 8), strides=(1, 1), padding="VALID"
            ),
            "input_shapes": [("B", 8, 8, 3)],
            "expected_output_shapes": [("B", 1, 1, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_8_TO_1_GLOBAL,
        },
    ],
)
class AvgPoolPlugin(FlaxAveragePoolPlugin):
    """IR-only plugin for flax.linen.avg_pool."""

    _PRIM: ClassVar[Primitive] = Primitive("linen.avg_pool")
    _PRIM.multiple_results = False
    _MODULES: ClassVar[tuple[str, ...]] = ("flax.linen.pooling", "flax.linen")


@AvgPoolPlugin._PRIM.def_impl
def _impl(x: Any, **params: Any) -> Any:
    return AvgPoolPlugin.call_original(x, **params)
