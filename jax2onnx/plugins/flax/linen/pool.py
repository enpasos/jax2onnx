# jax2onnx/plugins/flax/linen/pool.py

from __future__ import annotations

import math
from typing import Any, ClassVar

from flax.linen import pooling as linen_pooling
import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import JaxprEqn, Primitive
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._pooling import is_number
from jax2onnx.plugins.flax._pooling import FlaxPoolPlugin
from jax2onnx.plugins.plugin_system import register_native_primitive


POOL_PRIM: Primitive = Primitive("linen.pool")
POOL_PRIM.multiple_results = False


@register_native_primitive(
    jaxpr_primitive=POOL_PRIM.name,
    jax_doc="https://flax-linen.readthedocs.io/en/latest/api_reference/flax.linen/layers.html#flax.linen.pool",
    onnx=[
        {
            "component": "MaxPool",
            "doc": "https://onnx.ai/onnx/operators/onnx__MaxPool.html",
        },
        {
            "component": "AveragePool",
            "doc": "https://onnx.ai/onnx/operators/onnx__AveragePool.html",
        },
        {"component": "Mul", "doc": "https://onnx.ai/onnx/operators/onnx__Mul.html"},
        {"component": "Neg", "doc": "https://onnx.ai/onnx/operators/onnx__Neg.html"},
        {
            "component": "Transpose",
            "doc": "https://onnx.ai/onnx/operators/onnx__Transpose.html",
        },
    ],
    since="0.11.0",
    context="primitives.linen",
    component="pool",
    testcases=[
        {
            "testcase": "pool_max_basic",
            "callable": lambda x: linen_pooling.pool(
                x,
                -jnp.inf,
                jax.lax.max,
                window_shape=(2, 2),
                strides=(2, 2),
                padding="VALID",
            ),
            "input_shapes": [("B", 8, 8, 3)],
            "expected_output_shapes": [("B", 4, 4, 3)],
            "run_only_f32_variant": True,
        },
        {
            "testcase": "pool_min_basic",
            "callable": lambda x: linen_pooling.pool(
                x,
                jnp.inf,
                jax.lax.min,
                window_shape=(2, 2),
                strides=(2, 2),
                padding="VALID",
            ),
            "input_shapes": [("B", 8, 8, 3)],
            "expected_output_shapes": [("B", 4, 4, 3)],
            "run_only_f32_variant": True,
        },
        {
            "testcase": "pool_sum_basic",
            "callable": lambda x: linen_pooling.pool(
                x,
                0.0,
                jax.lax.add,
                window_shape=(2, 2),
                strides=(1, 1),
                padding="VALID",
            ),
            "input_shapes": [("B", 8, 8, 3)],
            "expected_output_shapes": [("B", 7, 7, 3)],
            "run_only_f32_variant": True,
        },
    ],
)
class PoolPlugin(FlaxPoolPlugin):
    """IR-only plugin for flax.linen.pool with a sum, a maximum or a minimum."""

    _PRIM: ClassVar[Primitive] = POOL_PRIM
    _FUNCTION: ClassVar[str] = "pool"
    _MODULES: ClassVar[tuple[str, ...]] = ("flax.linen.pooling", "flax.linen")
    # The functions of jax.lax, with the start values that leave their results as is.
    _STARTS: ClassVar[dict[str, float]] = {"add": 0.0, "max": -np.inf, "min": np.inf}

    @classmethod
    def _parameters(cls, inputs: Any, **arguments: Any) -> dict[str, Any] | None:
        params = super()._parameters(inputs, **arguments)
        if params is None:
            return None
        for name, start in cls._STARTS.items():
            if arguments["reduce_fn"] is getattr(jax.lax, name):
                # ONNX Runtime has no float64 kernel for AveragePool.
                exists = name != "add" or inputs.dtype != jnp.float64
                if exists and is_number(arguments["init"], start):
                    return {**params, "reduce_fn": name}
        return None

    @classmethod
    def _original_options(cls, **options: Any) -> dict[str, Any]:
        name = options["reduce_fn"]
        return {"init": cls._STARTS[name], "reduce_fn": getattr(jax.lax, name)}

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        reduction = eqn.params["reduce_fn"]
        if reduction == "add":
            # A sum is the mean times the number of elements.
            self._lower_pool(
                ctx,
                eqn,
                "AveragePool",
                scale=math.prod(eqn.params["window_shape"]),
            )
        else:
            self._lower_pool(ctx, eqn, "MaxPool", minimum=reduction == "min")


@PoolPlugin._PRIM.def_impl
def _impl_pool(x: Any, **params: Any) -> Any:
    return PoolPlugin.call_original(x, **params)
