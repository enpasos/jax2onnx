# jax2onnx/plugins/jax/random/random_bits.py

from __future__ import annotations

import math
from collections.abc import Sequence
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
from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.random import _threefry as tf
from jax2onnx.plugins.jax.random._prng_mode import threefry_enabled


def _shape_from_params(shape_param: Sequence[int]) -> tuple[int, ...]:
    dims: list[int] = []
    for dim in shape_param:
        if isinstance(dim, (int, np.integer)):
            dims.append(int(dim))
        else:
            raise NotImplementedError(
                "random_bits lowering currently requires static integer shapes"
            )
    return tuple(dims)


def _scalar_constant(ctx: LoweringContextProtocol, value: float) -> ir.Value:
    arr = np.asarray(value, dtype=np.float32)
    result: ir.Value = ctx.builder.add_initializer_from_scalar(
        name=ctx.fresh_name("const"), value=arr
    )
    return result


def _lower_threefry_bits(ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
    tf.require_partitionable()
    key_var = eqn.invars[0]
    out_var = eqn.outvars[0]
    bit_width = int(eqn.params.get("bit_width", 32))
    shape = tf.static_shape(eqn.params.get("shape", ()), "random_bits")
    key_shape = tf.static_shape(key_var.aval.shape, "random_bits")

    key = ctx.get_value_for_var(key_var, name_hint=ctx.fresh_name("rng_key"))
    k0, k1 = tf.key_halves(ctx, key, key_shape)
    k0, bshape = tf.expand_trailing(ctx, k0, key_shape, len(shape))
    k1, _ = tf.expand_trailing(ctx, k1, key_shape, len(shape))
    hi, lo = tf.iota_2x32(ctx, shape)
    y0, y1, out_shape = tf.threefry2x32(ctx, k0, k1, bshape, hi, lo, shape)

    target = numpy_dtype_to_ir(np.dtype(out_var.aval.dtype))
    if bit_width == 64:
        words: list[ir.Value] = []
        for y, hint in ((y0, "rand_bits_hi"), (y1, "rand_bits_lo")):
            w = cast(
                ir.Value,
                ctx.builder.Cast(
                    y, _outputs=[ctx.fresh_name(hint)], to=int(target.value)
                ),
            )
            w.type = ir.TensorType(target)
            _stamp_type_and_shape(w, out_shape)
            words.append(w)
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
            bits = cast(
                ir.Value,
                ctx.builder.Cast(
                    bits,
                    _outputs=[ctx.fresh_name("rand_bits_narrow")],
                    to=int(target.value),
                ),
            )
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
        {
            "component": "Floor",
            "doc": "https://onnx.ai/onnx/operators/onnx__Floor.html",
        },
        {"component": "Cast", "doc": "https://onnx.ai/onnx/operators/onnx__Cast.html"},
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
                ["RandomUniform -> RandomUniformLike -> Mul -> Floor -> Cast"],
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
    """Lower ``random_bits`` via RandomUniformLike + scaling + cast.

    With ``prng_mode="threefry"`` the bits are computed from the key with
    Threefry-2x32, as JAX does.
    """

    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        if threefry_enabled():
            _lower_threefry_bits(ctx, eqn)
            return
        key_var = eqn.invars[0]
        out_var = eqn.outvars[0]
        params = getattr(eqn, "params", {})
        bit_width = int(params.get("bit_width", 32))
        shape_param = params.get("shape", ())
        shape = _shape_from_params(shape_param)

        # Force materialisation of the key so upstream RNG nodes stay live.
        ctx.get_value_for_var(key_var, name_hint=ctx.fresh_name("rng_key"))

        uniform_val = cast(
            ir.Value,
            ctx.builder.RandomUniform(
                low=0.0,
                high=1.0,
                dtype=int(ir.DataType.FLOAT.value),
                shape=shape,
                _outputs=[ctx.fresh_name("rand_bits_uniform_template")],
            ),
        )
        uniform_val.type = ir.TensorType(ir.DataType.FLOAT)
        _stamp_type_and_shape(uniform_val, shape)

        # RandomUniformLike uses template shape and keeps ONNX coverage aligned with
        # Random*Like operator families.
        uniform_like = cast(
            ir.Value,
            ctx.builder.RandomUniformLike(
                uniform_val,
                low=0.0,
                high=1.0,
                dtype=int(ir.DataType.FLOAT.value),
                _outputs=[ctx.fresh_name("rand_bits_uniform")],
            ),
        )
        uniform_like.type = ir.TensorType(ir.DataType.FLOAT)
        _stamp_type_and_shape(uniform_like, shape)

        scale = float(math.ldexp(1.0, bit_width))
        scale_const = _scalar_constant(ctx, scale)
        scaled_val = cast(
            ir.Value,
            ctx.builder.Mul(
                uniform_like,
                scale_const,
                _outputs=[ctx.fresh_name("rand_bits_scaled")],
            ),
        )
        scaled_val.type = ir.TensorType(ir.DataType.FLOAT)
        _stamp_type_and_shape(scaled_val, shape)

        floored_val = cast(
            ir.Value,
            ctx.builder.Floor(scaled_val, _outputs=[ctx.fresh_name("rand_bits_floor")]),
        )
        floored_val.type = ir.TensorType(ir.DataType.FLOAT)
        _stamp_type_and_shape(floored_val, shape)

        # JAX types the bits by their width (uint8, uint16, uint32 or uint64);
        # a wider result would not match the consumers JAX traced for it.
        target_dtype = numpy_dtype_to_ir(np.dtype(out_var.aval.dtype))
        out_value = cast(
            ir.Value,
            ctx.builder.Cast(
                floored_val,
                _outputs=[ctx.fresh_name("rand_bits")],
                to=int(target_dtype.value),
            ),
        )
        out_value.type = ir.TensorType(target_dtype)
        _stamp_type_and_shape(out_value, shape)

        ctx.bind_value_for_var(out_var, out_value)
