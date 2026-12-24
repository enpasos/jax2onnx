# jax2onnx/plugins/jax/lax/_shift_utils.py

from __future__ import annotations

from typing import Final, Literal

import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import NativeLoweringContext
from jax2onnx.ir_utils import const_value_to_numpy, numpy_dtype_to_ir
from jax2onnx.plugins._utils import cast_value_to_dtype

# Source type -> (unsigned type of the same width, type BitShift runs in).
_SHIFT_TYPES: Final[dict[ir.DataType, tuple[ir.DataType, ir.DataType]]] = {
    ir.DataType.INT8: (ir.DataType.UINT8, ir.DataType.UINT8),
    ir.DataType.UINT8: (ir.DataType.UINT8, ir.DataType.UINT8),
    ir.DataType.INT16: (ir.DataType.UINT16, ir.DataType.UINT32),
    ir.DataType.UINT16: (ir.DataType.UINT16, ir.DataType.UINT32),
    ir.DataType.INT32: (ir.DataType.UINT32, ir.DataType.UINT32),
    ir.DataType.UINT32: (ir.DataType.UINT32, ir.DataType.UINT32),
    ir.DataType.INT64: (ir.DataType.UINT64, ir.DataType.UINT64),
    ir.DataType.UINT64: (ir.DataType.UINT64, ir.DataType.UINT64),
}


def lower_shift(
    ctx: NativeLoweringContext,
    eqn: JaxprEqn,
    *,
    direction: Literal["LEFT", "RIGHT"],
    arithmetic: bool = False,
    prefix: str,
) -> None:
    """Lower a shift to ONNX ``BitShift`` in the dtype of the equation's result.

    ``BitShift`` accepts unsigned operands only, so operands are reinterpreted
    as the unsigned type of the result's width and the result is cast back. CPU
    ONNX Runtime 1.31 lacks a uint16 kernel; 16-bit operands are zero-extended
    to uint32, which preserves the shifted bits once the result is truncated
    back to 16 bits.

    A logical shift by the bit width or more yields zero in JAX, and so does a
    negative amount, which becomes such a count. ONNX leaves the result open, and
    ONNX Runtime before 1.27 returns other values, so the result is multiplied by
    zero for such amounts, unless all amounts are known to be smaller.

    An ``arithmetic`` right shift fills with copies of the top bit, also for
    unsigned types. If that bit is set, the operand is inverted before and after
    a logical shift. The amount is limited to the width minus one, which fills
    the result with the top bit exactly as every larger amount does in JAX.
    """
    value_var, amount_var = eqn.invars
    (out_var,) = eqn.outvars
    value = ctx.require_value_for_var(value_var)
    amount = ctx.require_value_for_var(amount_var)

    dtype = numpy_dtype_to_ir(out_var.aval.dtype)
    if dtype not in _SHIFT_TYPES:
        raise NotImplementedError(f"{prefix}: unsupported dtype '{dtype}'")
    unsigned, work = _SHIFT_TYPES[dtype]
    output = ctx.allocate_value_for_var(
        out_var, name_hint=ctx.fresh_name(f"{prefix}_out")
    )

    def to_work(operand: ir.Value, hint: str) -> ir.Value:
        # Reinterpret signed bits first so the widening below zero-extends.
        operand = cast_value_to_dtype(ctx, operand, unsigned, name_hint=f"{hint}_u")
        return cast_value_to_dtype(ctx, operand, work, name_hint=f"{hint}_wide")

    def new_value(hint: str, shape: ir.Shape | None) -> ir.Value:
        return ir.Value(
            name=ctx.fresh_name(f"{prefix}_{hint}"),
            type=ir.TensorType(work),
            shape=shape,
        )

    bits = to_work(value, f"{prefix}_value")
    count = to_work(amount, f"{prefix}_amount")
    shifted = output if dtype == work else new_value("shifted", output.shape)

    info = np.iinfo(unsigned.numpy())
    if arithmetic:
        last_bit = ctx.bind_const_for_var(
            object(), np.asarray(info.bits - 1, dtype=work.numpy())
        )
        all_ones = ctx.bind_const_for_var(
            object(), np.asarray(info.max, dtype=work.numpy())
        )
        count = ctx.builder.op(
            "Min", [count, last_bit], output=new_value("count", count.shape)
        )
        top_bit = ctx.builder.op(
            "BitShift",
            [bits, last_bit],
            {"direction": "RIGHT"},
            output=new_value("top_bit", bits.shape),
        )
        mask = ctx.builder.op(
            "Mul", [top_bit, all_ones], output=new_value("mask", bits.shape)
        )
        bits = ctx.builder.op(
            "BitwiseXor", [bits, mask], output=new_value("folded", bits.shape)
        )
        logical = ctx.builder.op(
            "BitShift",
            [bits, count],
            {"direction": direction},
            output=new_value("logical", output.shape),
        )
        ctx.builder.op("BitwiseXor", [logical, mask], output=shifted)
    else:
        known = const_value_to_numpy(amount)
        is_defined = known is not None and np.all((known >= 0) & (known < info.bits))
        logical = shifted if is_defined else new_value("logical", output.shape)
        ctx.builder.op(
            "BitShift", [bits, count], {"direction": direction}, output=logical
        )
        if not is_defined:
            width = ctx.bind_const_for_var(
                object(), np.asarray(info.bits, dtype=work.numpy())
            )
            is_smaller = ir.Value(
                name=ctx.fresh_name(f"{prefix}_is_smaller"),
                type=ir.TensorType(ir.DataType.BOOL),
                shape=count.shape,
            )
            ctx.builder.op("Less", [count, width], output=is_smaller)
            factor = cast_value_to_dtype(
                ctx, is_smaller, work, name_hint=f"{prefix}_factor"
            )
            ctx.builder.op("Mul", [logical, factor], output=shifted)

    if dtype != work:
        if dtype != unsigned:
            shifted = cast_value_to_dtype(
                ctx, shifted, unsigned, name_hint=f"{prefix}_narrow"
            )
        ctx.builder.op("Cast", [shifted], {"to": int(dtype.value)}, output=output)
    ctx.bind_value_for_var(out_var, output)
