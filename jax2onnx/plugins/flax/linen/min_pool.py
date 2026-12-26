# jax2onnx/plugins/flax/linen/min_pool.py

from __future__ import annotations
from typing import Any, ClassVar

from flax.linen import pooling as linen_pooling

from jax2onnx._compat.jax import JaxprEqn, Primitive
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.plugin_system import register_native_primitive
from jax2onnx.plugins.flax._pooling import FlaxPoolPlugin


MIN_POOL_PRIM: Primitive = Primitive("linen.min_pool")
MIN_POOL_PRIM.multiple_results = False


@register_native_primitive(
    jaxpr_primitive=MIN_POOL_PRIM.name,
    jax_doc="https://flax-linen.readthedocs.io/en/latest/_modules/flax/linen/pooling.html",
    onnx=[
        {
            "component": "MaxPool",
            "doc": "https://onnx.ai/onnx/operators/onnx__MaxPool.html",
        },
        {"component": "Neg", "doc": "https://onnx.ai/onnx/operators/onnx__Neg.html"},
    ],
    since="0.11.0",
    context="primitives.linen",
    component="min_pool",
    testcases=[
        {
            "testcase": "min_pool",
            "callable": lambda x: linen_pooling.min_pool(
                x, window_shape=(2, 2), strides=(2, 2), padding="VALID"
            ),
            "input_shapes": [(1, 32, 32, 3)],
            "expected_output_shapes": [(1, 16, 16, 3)],
            "run_only_f32_variant": True,
        },
        {
            "testcase": "min_pool_same_padding",
            "callable": lambda x: linen_pooling.min_pool(
                x, window_shape=(2, 2), strides=(2, 2), padding="SAME"
            ),
            "input_shapes": [(1, 32, 32, 3)],
            "expected_output_shapes": [(1, 16, 16, 3)],
            "run_only_f32_variant": True,
        },
        {
            "testcase": "min_pool_basic",
            "callable": lambda x: linen_pooling.min_pool(
                x, window_shape=(2, 2), strides=(2, 2), padding="VALID"
            ),
            "input_shapes": [(1, 8, 8, 3)],
            "expected_output_shapes": [(1, 4, 4, 3)],
            "run_only_f32_variant": True,
        },
        {
            "testcase": "min_pool_same",
            "callable": lambda x: linen_pooling.min_pool(
                x, window_shape=(3, 3), strides=(2, 2), padding="SAME"
            ),
            "input_shapes": [("B", 10, 10, 3)],
            "expected_output_shapes": [("B", 5, 5, 3)],
            "run_only_f32_variant": True,
        },
    ],
)
class MinPoolPlugin(FlaxPoolPlugin):
    """IR-only plugin for flax.linen.min_pool."""

    _PRIM: ClassVar[Primitive] = MIN_POOL_PRIM
    _FUNCTION: ClassVar[str] = "min_pool"
    _MODULES: ClassVar[tuple[str, ...]] = ("flax.linen.pooling",)

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        self._lower_pool(ctx, eqn, "MaxPool", minimum=True)


@MinPoolPlugin._PRIM.def_impl
def _impl_min_pool(x: Any, **params: Any) -> Any:
    return MinPoolPlugin.call_original(x, **params)
