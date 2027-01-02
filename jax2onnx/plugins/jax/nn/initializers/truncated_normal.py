# jax2onnx/plugins/jax/nn/initializers/truncated_normal.py

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _initializer_callable(key: Any) -> Any:
    init = jax.nn.initializers.truncated_normal(stddev=1.0, dtype=jnp.float32)
    return init(key, (4, 5), jnp.float32)


@register_native_primitive(
    jaxpr_primitive="jax.nn.initializers.truncated_normal",
    context="primitives.nn",
    component="truncated_normal",
    since="0.7.1",
    testcases=[
        {
            "testcase": "initializer",
            "prng_mode": "threefry",
            "callable": _initializer_callable,
            "input_values": [np.zeros(2, np.uint32)],
            "expected_output_shapes": [(4, 5)],
            "expected_output_dtypes": [jnp.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["BitwiseXor"], must_absent=["RandomNormal", "RandomUniform"]
            ),
        },
        {
            "testcase": "random_truncated_normal_positional",
            "prng_mode": "threefry",
            "callable": lambda key: jax.random.truncated_normal(
                key, -2.0, 2.0, (3, 3), jnp.float32
            ),
            "input_values": [np.zeros(2, np.uint32)],
            "expected_output_shapes": [(3, 3)],
            "expected_output_dtypes": [jnp.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["BitwiseXor"], must_absent=["RandomNormal", "RandomUniform"]
            ),
        },
        {
            "testcase": "random_truncated_normal_threefry",
            "prng_mode": "threefry",
            "callable": lambda key: jax.random.truncated_normal(
                jax.random.wrap_key_data(key), -2.0, 2.0, (3, 3), jnp.float32
            ),
            "input_values": [np.array([0, 42], dtype=np.uint32)],
            "opset_version": 26,
            "expected_output_shapes": [(3, 3)],
            "expected_output_dtypes": [np.dtype(np.float32)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["BitCast:3x3"], must_absent=["RandomNormal", "RandomUniform"]
            ),
        },
        {
            "testcase": "random_truncated_normal_onnx",
            "callable": lambda key: jax.random.truncated_normal(
                key, -2.0, 2.0, (3, 3), jnp.float32
            ),
            "input_values": [np.zeros(2, np.uint32)],
            "prng_mode": "onnx",
            "opset_version": 21,
            "expected_output_shapes": [(3, 3)],
            "expected_output_dtypes": [np.dtype(np.float32)],
            "run_only_f32_variant": True,
            "skip_numeric_validation": True,
            "post_check_onnx_graph": EG(["RandomUniform:3x3x2 -> Mul"]),
        },
        {
            "testcase": "flax_dense_like_init",
            "prng_mode": "threefry",
            "callable": lambda key, x: jax.random.truncated_normal(
                key, -2.0, 2.0, (x.shape[-1], 128), jnp.float32
            ),
            "input_values": [
                np.zeros(2, np.uint32),
                np.ones((1, 10), np.float32),
            ],
            "expected_output_shapes": [(10, 128)],
            "expected_output_dtypes": [jnp.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["BitwiseXor"], must_absent=["RandomNormal", "RandomUniform"]
            ),
        },
    ],
)
class TruncatedNormalPlugin(PrimitiveLeafPlugin):
    """Document and test ``truncated_normal``, which is traced as JAX defines it.

    The sampler transforms uniform numbers, so ``prng_mode`` decides through
    ``random_bits`` whether the samples follow the key.
    """

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        raise NotImplementedError("No patch binds this primitive")
