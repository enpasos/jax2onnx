# jax2onnx/plugins/jax/random/random_bits.py

from __future__ import annotations

from typing import cast

import numpy as np
import onnx_ir as ir

import jax

from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._ir_shapes import _stamp_type_and_shape
from jax2onnx.plugins._utils import cast_value_to_dtype
from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.random import _threefry as tf
from jax2onnx.plugins.jax.random._onnx_random import uniform_bits
from jax2onnx.plugins.jax.random._prng_mode import (
    announce_random_numbers,
    threefry_enabled,
)


def _lower_threefry_bits(ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
    tf.require_partitionable()
    key_var = eqn.invars[0]
    out_var = eqn.outvars[0]
    tf.require_threefry_key(key_var.aval, "random_bits")
    bit_width = int(eqn.params.get("bit_width", 32))
    shape = tf.normalized_shape(eqn.params.get("shape", ()))
    key_shape = tf.normalized_shape(key_var.aval.shape)

    key = ctx.get_value_for_var(key_var, name_hint=ctx.fresh_name("rng_key"))
    k0, k1 = tf.key_halves(ctx, key, key_shape)
    k0, bshape = tf.expand_trailing(ctx, k0, key_shape, len(shape))
    k1, _ = tf.expand_trailing(ctx, k1, key_shape, len(shape))
    count = tf.counter(ctx, shape)
    y0, y1, out_shape = tf.threefry2x32(ctx, k0, k1, bshape, count, shape)

    target = numpy_dtype_to_ir(np.dtype(out_var.aval.dtype))
    if bit_width == 64:
        words = [
            cast_value_to_dtype(ctx, y, target, name_hint=hint)
            for y, hint in ((y0, "rand_bits_hi"), (y1, "rand_bits_lo"))
        ]
        amount = ctx.builder.add_initializer_from_array(
            name=ctx.fresh_name("rand_bits_shift"),
            array=np.asarray(32, dtype=np.uint64),
        )
        high = cast(
            ir.Value,
            ctx.builder.BitShift(
                words[0],
                amount,
                direction="LEFT",
                _outputs=[ctx.fresh_name("rand_bits_hi_shifted")],
            ),
        )
        high.type = ir.TensorType(target)
        _stamp_type_and_shape(high, out_shape)
        bits = cast(
            ir.Value,
            ctx.builder.BitwiseOr(
                high, words[1], _outputs=[ctx.fresh_name("rand_bits")]
            ),
        )
    else:
        bits = cast(
            ir.Value,
            ctx.builder.BitwiseXor(y0, y1, _outputs=[ctx.fresh_name("rand_bits")]),
        )
        bits.type = ir.TensorType(ir.DataType.UINT32)
        _stamp_type_and_shape(bits, out_shape)
        if bit_width != 32:
            bits = cast_value_to_dtype(ctx, bits, target, name_hint="rand_bits_narrow")
    bits.type = ir.TensorType(target)
    _stamp_type_and_shape(bits, out_shape)
    ctx.bind_value_for_var(out_var, bits)


@register_native_primitive(
    jaxpr_primitive="random_bits",
    jax_doc="https://jax.readthedocs.io/en/latest/_autosummary/jax.random.bits.html",
    onnx=[
        {
            "component": "RandomUniform",
            "doc": "https://onnx.ai/onnx/operators/onnx__RandomUniform.html",
        },
        {
            "component": "RandomUniformLike",
            "doc": "https://onnx.ai/onnx/operators/onnx__RandomUniformLike.html",
        },
        {"component": "Cast", "doc": "https://onnx.ai/onnx/operators/onnx__Cast.html"},
        {
            "component": "MatMul",
            "doc": "https://onnx.ai/onnx/operators/onnx__MatMul.html",
        },
    ],
    since="0.7.2",
    context="primitives.random",
    component="random_bits",
    testcases=[
        {
            "testcase": "random_bits_uint32",
            "callable": lambda: jax.random.bits(
                jax.random.PRNGKey(0), (4,), dtype=jax.numpy.uint32
            ),
            "input_shapes": [],
            "skip_numeric_validation": True,
            "post_check_onnx_graph": EG(
                ["RandomUniform:4x2 -> Mul:4x2 -> Cast:4x2 -> MatMul:4"],
            ),
        },
        {
            "testcase": "random_bits_threefry_uint32",
            "callable": lambda key: jax.random.bits(
                jax.random.wrap_key_data(key), (3, 4)
            ),
            "input_values": [np.array([0, 42], dtype=np.uint32)],
            "prng_mode": "threefry",
            "expected_output_shapes": [(3, 4)],
            "expected_output_dtypes": [np.dtype(np.uint32)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(["BitwiseXor:3x4"], no_unused_inputs=True),
        },
        {
            "testcase": "random_bits_threefry_uint8",
            "callable": lambda key: jax.random.bits(
                jax.random.wrap_key_data(key), (5,), dtype=jax.numpy.uint8
            ),
            "input_values": [np.array([7, 2**31 - 1], dtype=np.uint32)],
            "prng_mode": "threefry",
            "expected_output_shapes": [(5,)],
            "expected_output_dtypes": [np.dtype(np.uint8)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["BitwiseXor:5 -> Cast:5"], no_unused_inputs=True
            ),
        },
    ],
)
class RandomBitsPlugin(PrimitiveLeafPlugin):
    """Lower ``random_bits`` to random integers of ONNX, which ignore the key.

    With ``prng_mode="threefry"`` the bits are computed from the key with
    Threefry-2x32, as JAX does.
    """

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        if threefry_enabled():
            _lower_threefry_bits(ctx, eqn)
            return
        announce_random_numbers()
        # The result also has the axes of the keys, which jax.vmap adds.
        (out_var,) = eqn.outvars
        bits = uniform_bits(
            ctx, tf.normalized_shape(out_var.aval.shape), np.dtype(out_var.aval.dtype)
        )
        ctx.bind_value_for_var(out_var, bits)
