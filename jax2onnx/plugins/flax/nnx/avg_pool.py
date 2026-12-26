# jax2onnx/plugins/flax/nnx/avg_pool.py

from __future__ import annotations
from typing import Any, Callable, ClassVar, Final, Optional
from flax import nnx

from jax2onnx._compat.jax import Primitive
from jax2onnx.plugins.plugin_system import register_native_primitive
from jax2onnx.plugins.flax._pooling import FlaxAveragePoolPlugin
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG


# ------------------------------------------------------------------
# Graph-pattern expectations used by tests
# ------------------------------------------------------------------
_POOL_COUNTS: Final[dict[str, int]] = {
    "Transpose": 2,
    "AveragePool": 1,
    "GlobalAveragePool": 0,
    "Reshape": 0,
    "CastLike": 0,
    "Identity": 0,
}

_GLOBAL_POOL_COUNTS: Final[dict[str, int]] = {
    "Transpose": 2,
    "AveragePool": 0,
    "GlobalAveragePool": 1,
    "Reshape": 0,
    "CastLike": 0,
    "Identity": 0,
}


def _make_expect(
    path: str, *, symbols: Optional[dict[str, Optional[int]]] = None
) -> Callable[[Any], bool]:
    spec = [(path, {"counts": dict(_POOL_COUNTS)})]
    if symbols is None:
        return EG(spec, no_unused_inputs=True)
    return EG(spec, symbols=symbols, no_unused_inputs=True)


def _make_global_expect(
    path: str, *, symbols: Optional[dict[str, Optional[int]]] = None
) -> Callable[[Any], bool]:
    spec = [(path, {"counts": dict(_GLOBAL_POOL_COUNTS)})]
    if symbols is None:
        return EG(spec, no_unused_inputs=True)
    return EG(spec, symbols=symbols, no_unused_inputs=True)


EXPECT_32_TO_16: Final = _make_expect(
    "Transpose:Bx3x32x32 -> AveragePool:Bx3x16x16 -> Transpose:Bx16x16x3",
    symbols={"B": None},
)

EXPECT_8_TO_7: Final = _make_expect(
    "Transpose:Bx3x8x8 -> AveragePool:Bx3x7x7 -> Transpose:Bx7x7x3",
    symbols={"B": None},
)

EXPECT_10_TO_4: Final = _make_expect(
    "Transpose:Bx1x10x10 -> AveragePool:Bx1x4x4 -> Transpose:Bx4x4x1",
    symbols={"B": None},
)

EXPECT_8_TO_4: Final = _make_expect(
    "Transpose:Bx3x8x8 -> AveragePool:Bx3x4x4 -> Transpose:Bx4x4x3",
    symbols={"B": None},
)

EXPECT_8_TO_1_GLOBAL: Final = _make_global_expect(
    "Transpose:Bx3x8x8 -> GlobalAveragePool:Bx3x1x1 -> Transpose:Bx1x1x3",
    symbols={"B": None},
)


@register_native_primitive(
    jaxpr_primitive="nnx.avg_pool",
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
    since="0.1.0",
    context="primitives.nnx",
    component="avg_pool",
    testcases=[
        {
            "testcase": "avg_pool",
            "callable": lambda x: nnx.avg_pool(
                x, window_shape=(2, 2), strides=(2, 2), padding="VALID"
            ),
            "input_shapes": [("B", 32, 32, 3)],
            "expected_output_shapes": [("B", 16, 16, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_32_TO_16,
        },
        {
            "testcase": "avg_pool_same_padding",
            "callable": lambda x: nnx.avg_pool(
                x, window_shape=(2, 2), strides=(2, 2), padding="SAME"
            ),
            "input_shapes": [("B", 32, 32, 3)],
            "expected_output_shapes": [("B", 16, 16, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_32_TO_16,
        },
        {
            "testcase": "avg_pool_default_padding",
            "callable": lambda x: nnx.avg_pool(x, window_shape=(2, 2), strides=(2, 2)),
            "input_shapes": [("B", 32, 32, 3)],
            "expected_output_shapes": [("B", 16, 16, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_32_TO_16,
        },
        {
            "testcase": "avg_pool_stride1",
            "callable": lambda x: nnx.avg_pool(
                x, window_shape=(2, 2), strides=(1, 1), padding="VALID"
            ),
            "input_shapes": [("B", 8, 8, 3)],
            "expected_output_shapes": [("B", 7, 7, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_8_TO_7,
        },
        {
            "testcase": "avg_pool_win3x3_stride2",
            "callable": lambda x: nnx.avg_pool(
                x, window_shape=(3, 3), strides=(2, 2), padding="VALID"
            ),
            "input_shapes": [("B", 10, 10, 1)],
            "expected_output_shapes": [("B", 4, 4, 1)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_10_TO_4,
        },
        {
            "testcase": "avg_pool_stride_none",
            "callable": lambda x: nnx.avg_pool(
                x, window_shape=(2, 2), strides=None, padding="VALID"
            ),
            "input_shapes": [("B", 8, 8, 3)],
            "expected_output_shapes": [("B", 7, 7, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EXPECT_8_TO_7,
        },
        {
            "testcase": "avg_pool_count_include_pad_false",
            "callable": lambda x: nnx.avg_pool(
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
            "callable": lambda x: nnx.avg_pool(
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
    """IR-only plugin for flax.nnx.avg_pool."""

    _PRIM: ClassVar[Primitive] = Primitive("nnx.avg_pool")
    _PRIM.multiple_results = False
    _MODULES: ClassVar[tuple[str, ...]] = ("flax.nnx",)


@AvgPoolPlugin._PRIM.def_impl
def _impl(x: Any, **params: Any) -> Any:
    return AvgPoolPlugin.call_original(x, **params)
