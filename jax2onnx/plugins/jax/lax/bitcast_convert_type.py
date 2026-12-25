# jax2onnx/plugins/jax/lax/bitcast_convert_type.py

from __future__ import annotations

from typing import Any, Final, cast

import jax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.plugins._ir_shapes import _ensure_value_metadata, _stamp_type_and_shape
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._utils import cast_value_to_dtype
from jax2onnx.plugins.jax.lax._index_utils import _builder_op
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)

_BITCAST_MIN_OPSET: Final[int] = 26
# The decoding without BitCast extracts the fields with BitwiseAnd.
_DECODE_MIN_OPSET: Final[int] = 18

# Float formats that an integer of the same width can be decoded into without
# BitCast: (exponent bits, mantissa bits, exponent bias, compute dtype).
_FLOAT_FORMATS: Final[dict[ir.DataType, tuple[int, int, int, ir.DataType]]] = {
    ir.DataType.FLOAT16: (5, 10, 15, ir.DataType.FLOAT),
    ir.DataType.BFLOAT16: (8, 7, 127, ir.DataType.FLOAT),
    ir.DataType.FLOAT: (8, 23, 127, ir.DataType.FLOAT),
    ir.DataType.DOUBLE: (11, 52, 1023, ir.DataType.DOUBLE),
}
_UNSIGNED_OF_WIDTH: Final[dict[int, ir.DataType]] = {
    16: ir.DataType.UINT16,
    32: ir.DataType.UINT32,
    64: ir.DataType.UINT64,
}
_INTEGER_TYPES: Final[frozenset[ir.DataType]] = frozenset(
    {
        ir.DataType.INT16,
        ir.DataType.UINT16,
        ir.DataType.INT32,
        ir.DataType.UINT32,
        ir.DataType.INT64,
        ir.DataType.UINT64,
    }
)


@register_native_primitive(
    jaxpr_primitive="bitcast_convert_type",
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.bitcast_convert_type.html",
    onnx=[
        {
            "component": "BitCast",
            "doc": "https://onnx.ai/onnx/operators/onnx__BitCast.html",
        },
        {
            "component": "Identity",
            "doc": "https://onnx.ai/onnx/operators/onnx__Identity.html",
        },
        {
            "component": "BitShift",
            "doc": "https://onnx.ai/onnx/operators/onnx__BitShift.html",
        },
        {
            "component": "BitwiseAnd",
            "doc": "https://onnx.ai/onnx/operators/onnx__BitwiseAnd.html",
        },
        {
            "component": "Gather",
            "doc": "https://onnx.ai/onnx/operators/onnx__Gather.html",
        },
        {
            "component": "Where",
            "doc": "https://onnx.ai/onnx/operators/onnx__Where.html",
        },
    ],
    since="0.7.2",
    context="primitives.lax",
    component="bitcast_convert_type",
    testcases=[
        {
            "testcase": "bitcast_scalar_f32_to_i32",
            "callable": lambda x: jax.lax.bitcast_convert_type(x, new_dtype=jnp.int32),
            "input_values": [np.array(3.5, dtype=np.float32)],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(
                ["BitCast"],
                no_unused_inputs=True,
            ),
            "opset_version": 26,
            "run_only_f32_variant": True,
        },
        {
            "testcase": "bitcast_tensor_i32_to_f32",
            "callable": lambda x: jax.lax.bitcast_convert_type(
                x, new_dtype=jnp.float32
            ),
            "input_values": [np.array([0x3F800000, 0x40000000], dtype=np.uint32)],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG(
                ["BitCast:2"],
                no_unused_inputs=True,
            ),
            "opset_version": 26,
            "run_only_f32_variant": True,
        },
        {
            "testcase": "bitcast_u32_to_f32_below_opset_26",
            "callable": lambda x: jax.lax.bitcast_convert_type(
                x, new_dtype=jnp.float32
            ),
            "input_values": [
                np.array(
                    [
                        0x3F800000,
                        0x40490FDB,
                        0xC0000000,
                        0x00000001,
                        0x807FFFFF,
                        0x00800000,
                        0x7F7FFFFF,
                        0x7F800000,
                        0xFF800000,
                        0x80000000,
                        0x3FFFFFFF,
                    ],
                    dtype=np.uint32,
                )
            ],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG(
                ["Gather"],
                must_absent=["BitCast"],
                no_unused_inputs=True,
            ),
            "opset_version": 21,
            "run_only_f32_variant": True,
        },
        {
            "testcase": "bitcast_i32_to_f32_below_opset_26",
            "callable": lambda x: jax.lax.bitcast_convert_type(
                x, new_dtype=jnp.float32
            ),
            "input_values": [
                np.array([0x3F800000, -0x40000000, -1 << 31, 1], dtype=np.int32)
            ],
            "expected_output_dtypes": [np.float32],
            "post_check_onnx_graph": EG([], must_absent=["BitCast"]),
            "opset_version": 18,
            "run_only_f32_variant": True,
        },
        {
            "testcase": "bitcast_u16_to_f16_below_opset_26",
            "callable": lambda x: jax.lax.bitcast_convert_type(
                x, new_dtype=jnp.float16
            ),
            "input_values": [
                np.array(
                    [0x3C00, 0x0001, 0x83FF, 0x7BFF, 0x7C00, 0xFC00, 0x8000, 0x3555],
                    dtype=np.uint16,
                )
            ],
            "expected_output_dtypes": [np.float16],
            "post_check_onnx_graph": EG([], must_absent=["BitCast"]),
            "opset_version": 21,
            "run_only_f32_variant": True,
        },
        {
            "testcase": "bitcast_f32_to_i32_below_opset_26",
            "callable": lambda x: jax.lax.bitcast_convert_type(x, new_dtype=jnp.int32),
            "input_values": [
                np.array(
                    [0, -0.0, 1, -2, 3.1415927, 1e-45, -1e-40, 3.4028235e38, np.inf]
                    + [-np.inf, np.nan, 0.99999994, 2.0**-126, 16777215.0],
                    dtype=np.float32,
                )
            ],
            "expected_output_dtypes": [np.int32],
            "post_check_onnx_graph": EG(["Log", "Gather"], must_absent=["BitCast"]),
            "opset_version": 21,
            "run_only_f32_variant": True,
        },
        {
            "testcase": "bitcast_f16_to_u16_below_opset_26",
            "callable": lambda x: jax.lax.bitcast_convert_type(x, new_dtype=jnp.uint16),
            "input_values": [
                np.array([0, -0.0, 1, -2, 6e-8, 65504, -np.inf, 0.1], dtype=np.float16)
            ],
            "expected_output_dtypes": [np.uint16],
            "post_check_onnx_graph": EG(["Log", "Gather"], must_absent=["BitCast"]),
            "opset_version": 18,
            "run_only_f32_variant": True,
        },
        {
            "testcase": "bitcast_same_dtype_is_identity",
            "callable": lambda x: jax.lax.bitcast_convert_type(
                x, new_dtype=jnp.float32
            ),
            "input_values": [np.array([1.5, -2.0], dtype=np.float32)],
            "post_check_onnx_graph": EG(
                ["Identity:2"],
                must_absent=["BitCast"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
    ],
)
class BitcastConvertTypePlugin(PrimitiveLeafPlugin):
    """Lower ``lax.bitcast_convert_type`` via ONNX BitCast."""

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        operand_var = eqn.invars[0]
        out_var = eqn.outvars[0]
        target_dtype = numpy_dtype_to_ir(
            np.dtype(eqn.params.get("new_dtype", out_var.aval.dtype))
        )

        operand_val = ctx.get_value_for_var(
            operand_var, name_hint=ctx.fresh_name("bitcast_in")
        )
        out_spec = ctx.get_value_for_var(
            out_var, name_hint=ctx.fresh_name("bitcast_out")
        )

        desired_name = getattr(out_spec, "name", None) or ctx.fresh_name("BitCast")
        producer = getattr(out_spec, "producer", lambda: None)
        if callable(producer) and producer() is not None:
            desired_name = ctx.fresh_name("BitCast")

        operand_dtype = getattr(getattr(operand_val, "type", None), "dtype", None)
        if operand_dtype == target_dtype:
            # Reinterpreting a value as its own dtype is the identity.
            result = cast(
                ir.Value, ctx.builder.Identity(operand_val, _outputs=[desired_name])
            )
        else:
            opset = int(getattr(ctx.builder, "opset", 21))
            if opset < _BITCAST_MIN_OPSET and _can_decode(operand_dtype, target_dtype):
                if opset < _DECODE_MIN_OPSET:
                    raise NotImplementedError(
                        f"Below opset {_BITCAST_MIN_OPSET}, "
                        "lax.bitcast_convert_type from an integer to a float "
                        "uses BitwiseAnd, which requires opset "
                        f"{_DECODE_MIN_OPSET} or newer; got opset {opset}"
                    )
                # BitCast does not exist yet; assemble the float arithmetically.
                result = _decode_float_bits(
                    ctx, operand_val, target_dtype, desired_name
                )
            elif opset < _BITCAST_MIN_OPSET and _can_decode(
                target_dtype, operand_dtype
            ):
                result = _encode_float_bits(
                    ctx, operand_val, target_dtype, tuple(operand_var.aval.shape)
                )
            elif opset < _BITCAST_MIN_OPSET:
                raise NotImplementedError(
                    "lax.bitcast_convert_type lowers to ONNX BitCast, which "
                    f"requires opset {_BITCAST_MIN_OPSET} or newer; got opset "
                    f"{opset}"
                )
            else:
                result = cast(
                    ir.Value,
                    ctx.builder.BitCast(
                        operand_val,
                        _outputs=[desired_name],
                        to=int(target_dtype.value),
                    ),
                )
        result.type = ir.TensorType(target_dtype)
        result.shape = operand_val.shape
        _stamp_type_and_shape(result, tuple(getattr(out_var.aval, "shape", ())))
        _ensure_value_metadata(ctx, result)
        ctx.bind_value_for_var(out_var, result)


def _can_decode(operand_dtype: Any, target_dtype: Any) -> bool:
    if operand_dtype not in _INTEGER_TYPES or target_dtype not in _FLOAT_FORMATS:
        return False
    return bool(operand_dtype.bitwidth == target_dtype.bitwidth)


def _decode_float_bits(
    ctx: LoweringContextProtocol,
    bits: ir.Value,
    target_dtype: ir.DataType,
    out_name: str,
) -> ir.Value:
    """Reinterpret integer bits as a float with integer and float operators.

    BitCast entered ONNX in opset 26. Below that, the float is assembled from
    its fields as ``(-1)**sign * (lead + mantissa * 2**-M) * 2**(exp - bias)``.
    The mantissa converts to float exactly, ``lead + mantissa * 2**-M`` is
    exact, and the power of two comes from a table indexed by the exponent, so
    every finite value, signed zero and infinity is bit-exact. A NaN stays a
    NaN, but not its payload or sign. Formats narrower than float32 are assembled in
    float32 and cast, which is exact.
    """
    exp_bits, man_bits, bias, compute = _FLOAT_FORMATS[target_dtype]
    width = target_dtype.bitwidth
    same_width = _UNSIGNED_OF_WIDTH[width]
    # Fields of 16-bit patterns are extracted in uint32: CPU ONNX Runtime
    # before 1.32 has no uint16 BitShift.
    unsigned = ir.DataType.UINT32 if width == 16 else same_width
    np_unsigned = np.dtype(f"uint{unsigned.bitwidth}")
    np_compute = np.float32 if compute == ir.DataType.FLOAT else np.float64
    exp_max = (1 << exp_bits) - 1

    def const(array: Any, hint: str) -> ir.Value:
        value: ir.Value = ctx.builder.add_initializer_from_array(
            name=ctx.fresh_name(hint), array=np.asarray(array)
        )
        return value

    def op(name: str, *inputs: ir.Value, dtype: ir.DataType, **attrs: Any) -> ir.Value:
        out = cast(
            ir.Value,
            getattr(ctx.builder, name)(
                *inputs, _outputs=[ctx.fresh_name(f"bitcast_{name.lower()}")], **attrs
            ),
        )
        out.type = ir.TensorType(dtype)
        out.shape = bits.shape
        return out

    u = bits
    if u.dtype != same_width:
        u = op("Cast", u, dtype=same_width, to=int(same_width.value))
    if u.dtype != unsigned:
        u = op("Cast", u, dtype=unsigned, to=int(unsigned.value))

    # Fields of the bit pattern.
    sign = op(
        "BitShift",
        u,
        const(np_unsigned.type(width - 1), "bitcast_sign_shift"),
        dtype=unsigned,
        direction="RIGHT",
    )
    exponent = op(
        "BitwiseAnd",
        op(
            "BitShift",
            u,
            const(np_unsigned.type(man_bits), "bitcast_exp_shift"),
            dtype=unsigned,
            direction="RIGHT",
        ),
        const(np_unsigned.type(exp_max), "bitcast_exp_mask"),
        dtype=unsigned,
    )
    mantissa = op(
        "BitwiseAnd",
        u,
        const(np_unsigned.type((1 << man_bits) - 1), "bitcast_man_mask"),
        dtype=unsigned,
    )
    index = op("Cast", exponent, dtype=ir.DataType.INT64, to=int(ir.DataType.INT64))

    # Per-exponent tables: the implicit leading bit and the power of two.
    # Exponent 0 encodes zero and subnormals, exp_max infinity and NaN.
    with np.errstate(over="ignore"):
        exps: np.ndarray = np.arange(exp_max + 1)
        scale: np.ndarray = np.ldexp(np_compute(1), np.maximum(exps, 1) - bias).astype(
            np_compute
        )
        scale[exp_max] = np.inf
    lead: np.ndarray = np.ones(exp_max + 1, dtype=np_compute)
    lead[0] = 0
    is_special: np.ndarray = np.zeros(exp_max + 1, dtype=np.bool_)
    is_special[exp_max] = True

    man_float = op("Cast", mantissa, dtype=compute, to=int(compute.value))
    fraction = op(
        "Add",
        op(
            "Gather",
            const(lead, "bitcast_lead"),
            index,
            dtype=compute,
            axis=0,
        ),
        op(
            "Mul",
            man_float,
            const(np_compute(2.0**-man_bits), "bitcast_man_scale"),
            dtype=compute,
        ),
        dtype=compute,
    )
    magnitude = op(
        "Mul",
        fraction,
        op("Gather", const(scale, "bitcast_scale"), index, dtype=compute, axis=0),
        dtype=compute,
    )
    is_nan = op(
        "And",
        op(
            "Gather",
            const(is_special, "bitcast_special"),
            index,
            dtype=ir.DataType.BOOL,
            axis=0,
        ),
        op("Cast", mantissa, dtype=ir.DataType.BOOL, to=int(ir.DataType.BOOL)),
        dtype=ir.DataType.BOOL,
    )
    magnitude = op(
        "Where",
        is_nan,
        const(np_compute(np.nan), "bitcast_nan"),
        magnitude,
        dtype=compute,
    )
    # Multiply by +1 or -1 rather than select with Where: ONNX Runtime 1.32's
    # Where returns +0.0 where the selected value is -0.0.
    sign_factor = op(
        "Gather",
        const(np.array([1, -1], dtype=np_compute), "bitcast_sign_factor"),
        op("Cast", sign, dtype=ir.DataType.INT64, to=int(ir.DataType.INT64)),
        dtype=compute,
        axis=0,
    )
    signed = op("Mul", magnitude, sign_factor, dtype=compute)
    result = cast(
        ir.Value,
        (
            ctx.builder.Cast(signed, _outputs=[out_name], to=int(target_dtype.value))
            if compute != target_dtype
            else ctx.builder.Identity(signed, _outputs=[out_name])
        ),
    )
    return result


def _encode_float_bits(
    ctx: LoweringContextProtocol,
    value: ir.Value,
    target_dtype: ir.DataType,
    shape: tuple[Any, ...],
) -> ir.Value:
    """Compute the bits of a float as an integer, for opsets without BitCast.

    With ``ulp`` as the distance between two floats around ``value``, its bits
    are ``exponent * 2**M + abs(value) / ulp``. All steps are exact in float64.
    A NaN gives the bits of the default NaN, without its payload or sign.
    """
    if value.dtype is None:
        raise TypeError("bitcast_convert_type needs an operand of a known type")
    exp_bits, man_bits, bias, _ = _FLOAT_FORMATS[value.dtype]
    exp_min = 1 - bias
    exponents: np.ndarray = np.arange(exp_min, bias + 1)
    double, int64, boolean = ir.DataType.DOUBLE, ir.DataType.INT64, ir.DataType.BOOL

    def const(array: Any) -> ir.Value:
        return ctx.bind_const_for_var(object(), np.asarray(array))

    def op(
        name: str, *inputs: ir.Value, dtype: ir.DataType, **attributes: Any
    ) -> ir.Value:
        return _builder_op(
            ctx,
            name,
            inputs,
            name_hint=f"bitcast_{name.lower()}",
            dtype=dtype,
            shape=shape,
            attributes=attributes,
        )

    x = cast_value_to_dtype(ctx, value, double, name_hint="bitcast_wide")
    zero, one = const(0.0), const(1.0)
    magnitude = op("Abs", x, dtype=double)
    is_zero = op("Equal", magnitude, zero, dtype=boolean)
    is_nan = op("IsNaN", x, dtype=boolean)
    is_infinite = op("IsInf", x, dtype=boolean)
    is_special = op(
        "Or", is_zero, op("Or", is_nan, is_infinite, dtype=boolean), dtype=boolean
    )
    regular = op("Where", is_special, one, magnitude, dtype=double)

    # The logarithm can round to a neighboring exponent. Subnormal numbers
    # share the lowest one.
    guess = op(
        "Mul", op("Log", regular, dtype=double), const(1 / np.log(2)), dtype=double
    )
    index = op(
        "Cast",
        op(
            "Sub", op("Floor", guess, dtype=double), const(float(exp_min)), dtype=double
        ),
        dtype=int64,
        to=int(int64.value),
    )
    limits = const(np.int64(0)), const(np.int64(len(exponents) - 1))
    index = op("Clip", index, *limits, dtype=int64)
    power = op("Gather", const(np.ldexp(1.0, exponents)), index, dtype=double, axis=0)
    ratio = op("Div", regular, power, dtype=double)
    for name, limit, step in (("GreaterOrEqual", 2.0, 1), ("Less", 1.0, -1)):
        wrong = op(name, ratio, const(limit), dtype=boolean)
        correction = op("Where", wrong, const(np.int64(step)), limits[0], dtype=int64)
        index = op("Add", index, correction, dtype=int64)
    index = op("Clip", index, *limits, dtype=int64)
    ulps = const(np.ldexp(1.0, exponents - man_bits))
    ulp = op("Gather", ulps, index, dtype=double, axis=0)
    steps = op(
        "Cast", op("Div", regular, ulp, dtype=double), dtype=int64, to=int(int64.value)
    )
    exponent_field = op("Mul", index, const(np.int64(1 << man_bits)), dtype=int64)
    bits = op("Add", exponent_field, steps, dtype=int64)

    infinity = ((1 << exp_bits) - 1) << man_bits
    for condition, pattern in (
        (is_zero, 0),
        (is_infinite, infinity),
        (is_nan, infinity | 1 << (man_bits - 1)),
    ):
        bits = op("Where", condition, const(np.int64(pattern)), bits, dtype=int64)
    # The reciprocal tells the two zeros apart.
    signed = op("Where", is_zero, op("Div", one, x, dtype=double), x, dtype=double)
    negative = op("Less", signed, zero, dtype=boolean)
    sign_bit = const(np.int64(-1 << (value.dtype.bitwidth - 1)))
    sign = op("Where", negative, sign_bit, limits[0], dtype=int64)
    bits = op("Add", bits, sign, dtype=int64)
    # Integer casts keep the low bits, so this also gives unsigned patterns.
    return cast_value_to_dtype(ctx, bits, target_dtype, name_hint="bitcast_bits")
