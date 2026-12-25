# jax2onnx/plugins/jax/lax/_copies.py

"""Operations that return their operands unchanged."""

from __future__ import annotations

import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import stamp_shape_of_var


def copy_values(ctx: LoweringContextProtocol, eqn: JaxprEqn, *, name: str) -> None:
    """Write an ``Identity`` node for each operand of ``eqn``."""
    for operand, result in zip(eqn.invars, eqn.outvars, strict=True):
        value = ctx.require_value_for_var(operand)
        copy = ir.Value(name=ctx.fresh_name(name), type=value.type)
        stamp_shape_of_var(copy, result)
        ctx.builder.op("Identity", [value], output=copy)
        ctx.bind_value_for_var(result, copy)
