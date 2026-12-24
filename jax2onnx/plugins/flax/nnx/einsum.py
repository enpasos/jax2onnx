# jax2onnx/plugins/flax/nnx/einsum.py

from __future__ import annotations

from typing import Final

import numpy as np
from flax import nnx

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    construct_and_call,
    register_native_primitive,
    with_requested_dtype,
    with_rng_seed,
)

EXPECT_EINSUM_ONLY: Final = EG(
    [
        (
            "Einsum",
            {
                "counts": {
                    "Einsum": 1,
                    "Add": 0,
                }
            },
        )
    ]
)


EXPECT_EINSUM_WITH_BIAS: Final = EG(
    [
        (
            "Einsum -> Add",
            {
                "counts": {
                    "Einsum": 1,
                    "Add": 1,
                }
            },
        )
    ]
)


@register_native_primitive(
    jaxpr_primitive="nnx_einsum_module",
    jax_doc="https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/nn/linear.html#flax.nnx.Einsum",
    onnx=[
        {
            "component": "Einsum",
            "doc": "https://onnx.ai/onnx/operators/onnx__Einsum.html",
        },
        {"component": "Add", "doc": "https://onnx.ai/onnx/operators/onnx__Add.html"},
    ],
    since="0.4.2",
    context="primitives.nnx",
    component="einsum",
    testcases=[
        {
            "testcase": "einsum_module_with_bias",
            "callable": construct_and_call(
                nnx.Einsum,
                "nta,hab->nthb",
                (8, 2, 4),
                (8, 4),
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(16, 11, 2)],
            "post_check_onnx_graph": EXPECT_EINSUM_WITH_BIAS,
        },
        {
            "testcase": "einsum_module_no_bias",
            "callable": construct_and_call(
                nnx.Einsum,
                "nta,hab->nthb",
                (8, 2, 4),
                None,
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [(16, 11, 2)],
            "post_check_onnx_graph": EXPECT_EINSUM_ONLY,
        },
        {
            "testcase": "einsum_module_bias_between_batch_axes",
            "callable": construct_and_call(
                nnx.Einsum,
                "nta,ab->nbt",
                (2, 4),
                (4,),
                bias_init=nnx.initializers.normal(),
                dtype=with_requested_dtype(),
                param_dtype=with_requested_dtype(),
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 11, 2)],
        },
        {
            "testcase": "einsum_module_float16_computation",
            "callable": construct_and_call(
                nnx.Einsum,
                "nta,ab->ntb",
                (2, 4),
                (4,),
                dtype=np.float16,
                rngs=with_rng_seed(0),
            ),
            "input_shapes": [("B", 11, 2)],
            "run_only_f32_variant": True,
            "expected_output_dtypes": [np.float16],
            "atol": 1e-3,  # one step of float16
        },
    ],
)
class EinsumModulePlugin(PrimitiveLeafPlugin):
    """``nnx.Einsum`` consists of ``jnp.einsum`` and an addition."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        raise NotImplementedError("nnx.Einsum is exported as jnp.einsum")
