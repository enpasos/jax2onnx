# jax2onnx/plugins/jax/random/random_fold_in.py

"""Lowering for ``random_fold_in``.

By default the incoming key is forwarded unchanged: the default ``prng_mode``
only needs deterministic PRNG plumbing for modules that never consume random
bits (e.g. nnx.Dropout in inference mode). With ``prng_mode="threefry"`` the
key is folded with Threefry-2x32, as JAX does.
"""

from __future__ import annotations

from typing import cast

import jax
import numpy as np
import onnx_ir as ir

from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.plugins.jax.random import _threefry as tf
from jax2onnx.plugins.jax.random._prng_mode import threefry_enabled
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _identity(
    ctx: LoweringContextProtocol, value: ir.Value, name_hint: str
) -> ir.Value:
    result = cast(
        ir.Value,
        ctx.builder.Identity(value, _outputs=[ctx.fresh_name(name_hint)]),
    )
    if getattr(value, "type", None) is not None:
        result.type = value.type
    if getattr(value, "shape", None) is not None:
        result.shape = value.shape
    return result


def _lower_threefry_fold_in(
    ctx: LoweringContextProtocol, eqn: JaxprEqn, key_value: ir.Value
) -> None:
    """``threefry_2x32(key, [0, data])`` per key, broadcast over keys and data."""
    key_var, msg_var = eqn.invars[:2]
    out_var = eqn.outvars[0]
    key_shape = tf.static_shape(key_var.aval.shape, "random_fold_in")
    msg_shape = tf.static_shape(msg_var.aval.shape, "random_fold_in")
    out_shape = tf.static_shape(out_var.aval.shape, "random_fold_in")

    k0, k1 = tf.key_halves(ctx, key_value, key_shape)
    msg = ctx.get_value_for_var(msg_var, name_hint=ctx.fresh_name("prng_fold_in_d"))
    msg_dtype = getattr(getattr(msg, "type", None), "dtype", None)
    if msg_dtype != ir.DataType.UINT32:
        msg = cast(
            ir.Value,
            ctx.builder.Cast(
                msg,
                _outputs=[ctx.fresh_name("prng_fold_in_d_u32")],
                to=int(ir.DataType.UINT32.value),
            ),
        )
        msg.type = ir.TensorType(ir.DataType.UINT32)
        msg.shape = ir.Shape(msg_shape)
    zero = tf.const_u32(ctx, 0, "prng_fold_in_hi")
    y0, y1, shape = tf.threefry2x32(ctx, k0, k1, key_shape, zero, msg, msg_shape)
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
            "component": "Identity",
            "doc": "https://onnx.ai/onnx/operators/onnx__Identity.html",
        }
    ],
    since="0.2.0",
    context="primitives.random",
    component="random_fold_in",
    testcases=[
        {
            "testcase": "random_fold_in_passthrough",
            "callable": lambda key, msg: key,
            "input_shapes": [(2,), ()],
            "input_dtypes": [np.uint32, np.uint32],
            "input_values": [
                np.array([0x1234_5678, 0x9ABC_DEF0], dtype=np.uint32),
                np.array(7, dtype=np.uint32),
            ],
            "expected_output_shapes": [(2,)],
            "expected_output_dtypes": [np.dtype(np.uint32)],
            "post_check_onnx_graph": EG([]),
        },
        {
            "testcase": "random_fold_in_threefry",
            "callable": lambda key: jax.random.key_data(
                jax.random.fold_in(jax.random.wrap_key_data(key), 7)
            ),
            "input_values": [np.array([0, 42], dtype=np.uint32)],
            "prng_mode": "threefry",
            "expected_output_shapes": [(2,)],
            "expected_output_dtypes": [np.dtype(np.uint32)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(["Concat:2"], no_unused_inputs=True),
        },
    ],
)
class RandomFoldInPlugin(PrimitiveLeafPlugin):
    """Forward the incoming key; sufficient for deterministic inference paths."""

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        key_var = eqn.invars[0]
        out_var = eqn.outvars[0]

        key_value = ctx.get_value_for_var(
            key_var, name_hint=ctx.fresh_name("prng_fold_in_in")
        )
        if threefry_enabled():
            _lower_threefry_fold_in(ctx, eqn, key_value)
            return
        out_value = _identity(ctx, key_value, name_hint="prng_fold_in_out")
        ctx.bind_value_for_var(out_var, out_value)
