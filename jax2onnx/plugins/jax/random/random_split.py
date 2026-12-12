# jax2onnx/plugins/jax/random/random_split.py

"""Lowering for ``random_split`` with Threefry-2x32.

There was no lowering for ``random_split`` before, so it uses the
key-faithful Threefry lowering in every ``prng_mode``.
"""

from __future__ import annotations

import jax
import numpy as np

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.random import _threefry as tf
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


@register_native_primitive(
    jaxpr_primitive="random_split",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.random.split.html",
    onnx=[
        {"component": "Add", "doc": "https://onnx.ai/onnx/operators/onnx__Add.html"},
        {
            "component": "BitShift",
            "doc": "https://onnx.ai/onnx/operators/onnx__BitShift.html",
        },
        {
            "component": "BitwiseXor",
            "doc": "https://onnx.ai/onnx/operators/onnx__BitwiseXor.html",
        },
    ],
    since="0.20.0",
    context="primitives.random",
    component="random_split",
    testcases=[
        {
            "testcase": "random_split_threefry",
            "callable": lambda key: jax.random.key_data(
                jax.random.split(jax.random.wrap_key_data(key), 3)
            ),
            "input_values": [np.array([0, 42], dtype=np.uint32)],
            "expected_output_shapes": [(3, 2)],
            "expected_output_dtypes": [np.dtype(np.uint32)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(["Concat:3x2"], no_unused_inputs=True),
        },
        {
            "testcase": "random_split_threefry_batched_keys",
            "callable": lambda keys: jax.random.key_data(
                jax.vmap(lambda k: jax.random.split(k, (2, 2)))(
                    jax.random.wrap_key_data(keys)
                )
            ),
            "input_values": [np.array([[0, 1], [7, 2**31 - 1]], dtype=np.uint32)],
            "expected_output_shapes": [(2, 2, 2, 2)],
            "expected_output_dtypes": [np.dtype(np.uint32)],
            "run_only_f32_variant": True,
        },
    ],
)
class RandomSplitPlugin(PrimitiveLeafPlugin):
    """Lower ``random_split`` to Threefry-2x32 over the split indices."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        tf.require_partitionable()
        key_var = eqn.invars[0]
        out_var = eqn.outvars[0]
        tf.require_threefry_key(key_var.aval, "random_split")
        shape = tf.static_shape(eqn.params.get("shape", ()), "random_split")
        key_shape = tf.static_shape(key_var.aval.shape, "random_split")

        key = ctx.get_value_for_var(key_var, name_hint=ctx.fresh_name("prng_key"))
        k0, k1 = tf.key_halves(ctx, key, key_shape)
        k0, bshape = tf.expand_trailing(ctx, k0, key_shape, len(shape))
        k1, _ = tf.expand_trailing(ctx, k1, key_shape, len(shape))
        count = tf.counter(ctx, shape)
        y0, y1, out_shape = tf.threefry2x32(ctx, k0, k1, bshape, count, shape)
        out = tf.stack_key(ctx, y0, y1, out_shape, ctx.fresh_name("prng_split"))
        ctx.bind_value_for_var(out_var, out)
