# jax2onnx/plugins/jax/random/random_fold_in.py

"""Lowering for ``random_fold_in``.

Folding data into a key is integer arithmetic, so it follows JAX's Threefry-2x32
in every ``prng_mode``. Operators that ignore the key leave it unused, and the
optimizer removes it.
"""

from __future__ import annotations

import jax
import numpy as np
import onnx_ir as ir

from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.plugins.jax.random import _threefry as tf
from jax2onnx.plugins._utils import cast_value_to_dtype
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _lower_threefry_fold_in(
    ctx: LoweringContextProtocol, eqn: JaxprEqn, key_value: ir.Value
) -> None:
    """``threefry_2x32(key, [0, data])`` per key, broadcast over keys and data."""
    key_var, msg_var = eqn.invars[:2]
    out_var = eqn.outvars[0]
    tf.require_threefry_key(key_var.aval, "random_fold_in")
    key_shape = tf.normalized_shape(key_var.aval.shape)
    msg_shape = tf.normalized_shape(msg_var.aval.shape)
    out_shape = tf.normalized_shape(out_var.aval.shape)

    k0, k1 = tf.key_halves(ctx, key_value, key_shape)
    msg = ctx.get_value_for_var(msg_var, name_hint=ctx.fresh_name("prng_fold_in_d"))
    msg = cast_value_to_dtype(
        ctx, msg, ir.DataType.UINT32, name_hint="prng_fold_in_d_u32"
    )
    y0, y1, shape = tf.threefry2x32(ctx, k0, k1, key_shape, msg, msg_shape)
    if tuple(shape) != out_shape:
        raise NotImplementedError(
            f"random_fold_in: unexpected broadcast {shape} for output {out_shape}"
        )
    out = tf.stack_key(ctx, y0, y1, shape, ctx.fresh_name("prng_fold_in_out"))
    ctx.bind_value_for_var(out_var, out)


@register_native_primitive(
    jaxpr_primitive="random_fold_in",
    jax_doc="https://jax.readthedocs.io/en/latest/_autosummary/jax.random.fold_in.html",
    onnx=[
        {
            "component": "BitwiseXor",
            "doc": "https://onnx.ai/onnx/operators/onnx__BitwiseXor.html",
        }
    ],
    since="0.2.0",
    context="primitives.random",
    component="random_fold_in",
    testcases=[
        {
            "testcase": "random_fold_in_threefry",
            "callable": lambda key: jax.random.key_data(
                jax.random.fold_in(jax.random.wrap_key_data(key), 7)
            ),
            "input_values": [np.array([0, 42], dtype=np.uint32)],
            "expected_output_shapes": [(2,)],
            "expected_output_dtypes": [np.dtype(np.uint32)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(["Concat:2"], no_unused_inputs=True),
        },
    ],
)
class RandomFoldInPlugin(PrimitiveLeafPlugin):
    """Fold data into a key with Threefry-2x32."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        key_value = ctx.get_value_for_var(
            eqn.invars[0], name_hint=ctx.fresh_name("prng_fold_in_in")
        )
        _lower_threefry_fold_in(ctx, eqn, key_value)
