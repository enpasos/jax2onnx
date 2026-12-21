# jax2onnx/plugins/jax/lax/_shift_utils.py

from __future__ import annotations

from typing import Final

import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._utils import cast_value_to_dtype

_SIGNED_TO_UNSIGNED: Final[dict[ir.DataType, ir.DataType]] = {
    ir.DataType.INT8: ir.DataType.UINT8,
    ir.DataType.INT16: ir.DataType.UINT16,
    ir.DataType.INT32: ir.DataType.UINT32,
    ir.DataType.INT64: ir.DataType.UINT64,
}


def lower_logical_bitshift(
    ctx: LoweringContextProtocol,
    eqn: JaxprEqn,
    *,
    direction: str,
    prefix: str,
) -> None:
    """Lower a logical left/right shift to ONNX ``BitShift``.

    ``BitShift`` accepts unsigned operands only, so signed operands are
    reinterpreted as the unsigned type of the same width and the result is cast
    back. CPU ONNX Runtime 1.31 lacks a uint16 kernel; 16-bit operands are
    zero-extended to uint32, which preserves both logical shift directions once
    the result is truncated back to 16 bits. A negative signed shift amount
    becomes a count at least the bit width, which yields zero as in JAX.
    """
    lhs_var, rhs_var = eqn.invars
    out_var = eqn.outvars[0]

    lhs_val = ctx.get_value_for_var(
        lhs_var, name_hint=ctx.fresh_name(f"{prefix}_input")
    )
    rhs_val = ctx.get_value_for_var(
        rhs_var, name_hint=ctx.fresh_name(f"{prefix}_shift")
    )
    out_spec = ctx.get_value_for_var(out_var, name_hint=ctx.fresh_name(f"{prefix}_out"))

    source_dtype = lhs_val.dtype
    if source_dtype is None:
        raise TypeError(f"{prefix}: operand dtype is unknown")
    unsigned = _SIGNED_TO_UNSIGNED.get(source_dtype, source_dtype)
    work = ir.DataType.UINT32 if unsigned == ir.DataType.UINT16 else unsigned

    if work == source_dtype:
        desired_name = getattr(out_spec, "name", None) or ctx.fresh_name(
            f"{prefix}_out"
        )
        producer = getattr(out_spec, "producer", lambda: None)
        if callable(producer) and producer() is not None:
            desired_name = ctx.fresh_name(f"{prefix}_out")
        result = ctx.builder.BitShift(
            lhs_val,
            rhs_val,
            direction=direction,
            _outputs=[desired_name],
        )
        if getattr(out_spec, "type", None) is not None:
            result.type = out_spec.type
        if getattr(out_spec, "shape", None) is not None:
            result.shape = out_spec.shape
        ctx.bind_value_for_var(out_var, result)
        return

    def _to_work(value: ir.Value, hint: str) -> ir.Value:
        # Reinterpret signed bits first so the widening below zero-extends.
        value = cast_value_to_dtype(ctx, value, unsigned, name_hint=f"{hint}_u")
        return cast_value_to_dtype(ctx, value, work, name_hint=f"{hint}_wide")

    shifted = ctx.builder.op(
        "BitShift",
        [
            _to_work(lhs_val, f"{prefix}_value"),
            _to_work(rhs_val, f"{prefix}_amount"),
        ],
        {"direction": direction},
        output=ir.Value(
            name=ctx.fresh_name(f"{prefix}_shifted"),
            type=ir.TensorType(work),
            shape=out_spec.shape,
        ),
    )
    narrowed = cast_value_to_dtype(ctx, shifted, unsigned, name_hint=f"{prefix}_narrow")
    result = cast_value_to_dtype(
        ctx, narrowed, source_dtype, name_hint=f"{prefix}_result"
    )
    ctx.bind_value_for_var(out_var, result)
