# jax2onnx/plugins/equinox/eqx/nn/batch_norm.py

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar

import equinox as eqx
import jax
from jax.core import ShapedArray
from jax.extend.core import Primitive

from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    construct_and_call,
    register_native_primitive,
)


def _batch_norm_inference() -> Callable[[jax.Array], jax.Array]:
    layer = eqx.nn.BatchNorm(
        input_size=3, axis_name="batch", inference=True, mode="ema"
    )
    state = eqx.nn.State(layer)
    return lambda x: layer(x, state)[0]


@register_native_primitive(
    jaxpr_primitive="eqx.nn.batch_norm",
    jax_doc="https://docs.kidger.site/equinox/api/nn/normalisation/#equinox.nn.BatchNorm",
    onnx=[
        {
            "component": "BatchNormalization",
            "doc": "https://onnx.ai/onnx/operators/onnx__BatchNormalization.html",
        }
    ],
    since="0.12.2",
    context="primitives.eqx",
    component="batch_norm",
    testcases=[
        {
            "testcase": "eqx_batch_norm_inference",
            "callable": construct_and_call(_batch_norm_inference),
            "input_shapes": [(3, 4, 4)],
            "expected_output_shapes": [(3, 4, 4)],
            "run_only_f32_variant": True,
        },
    ],
)
class BatchNormPlugin(PrimitiveLeafPlugin):
    """IR-only support marker for ``equinox.nn.BatchNorm`` via JAX ops."""

    _PRIM: ClassVar[Primitive] = Primitive("eqx.nn.batch_norm")
    _PRIM.multiple_results = False
    _ABSTRACT_EVAL_BOUND: ClassVar[bool] = False

    @staticmethod
    def abstract_eval(x: ShapedArray, *args: object, **kwargs: object) -> ShapedArray:
        del args, kwargs
        return ShapedArray(x.shape, x.dtype)

    def lower(self, ctx: object, eqn: object) -> None:
        raise NotImplementedError(
            "BatchNorm primitive should not reach lowering; it is inlined."
        )
