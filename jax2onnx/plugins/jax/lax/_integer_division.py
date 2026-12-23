# jax2onnx/plugins/jax/lax/_integer_division.py

"""Integer division with the results that JAX defines for a zero divisor."""

from __future__ import annotations

from typing import Any

import numpy as np
import onnx_ir as ir

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.lax._index_utils import _builder_op


def _is_nonzero_constant(value: ir.Value) -> bool:
    constant = ir.convenience.get_const_tensor(value)
    # A graph input keeps its default only until the caller overrides it.
    return (
        constant is not None
        and not value.is_graph_input()
        and bool(np.all(constant.numpy()))
    )


def nonzero_divisor(
    ctx: LoweringContextProtocol, y: ir.Value, *, shape: tuple[Any, ...]
) -> tuple[ir.Value, ir.Value | None]:
    """Replace zeros in an integer divisor by one, and mark where they were.

    ONNX Runtime stops at a zero divisor. The mark is None if there is none.
    """
    if _is_nonzero_constant(y):
        return y, None
    if y.dtype is None:
        raise TypeError("Integer division needs operands of a known type")
    zero, one = (
        ctx.bind_const_for_var(object(), np.asarray(number, dtype=y.dtype.numpy()))
        for number in (0, 1)
    )
    is_zero = _builder_op(
        ctx,
        "Equal",
        [y, zero],
        name_hint="divisor_is_zero",
        dtype=ir.DataType.BOOL,
        shape=shape,
    )
    divisor = _builder_op(
        ctx,
        "Where",
        [is_zero, one, y],
        name_hint="nonzero_divisor",
        dtype=y.dtype,
        shape=shape,
    )
    return divisor, is_zero


def truncated_quotient(
    ctx: LoweringContextProtocol,
    x: ir.Value,
    y: ir.Value,
    *,
    shape: tuple[Any, ...],
    y_shape: tuple[Any, ...],
    name_hint: str,
) -> tuple[ir.Value, ir.Value | None]:
    """Divide integers of one type and round toward zero.

    For a zero divisor JAX continues with all bits set, a value that programs
    often discard with ``jnp.where``. The second result marks these places, or
    is None if there cannot be any.
    """
    divisor, is_zero = nonzero_divisor(ctx, y, shape=y_shape)
    quotient = _builder_op(
        ctx, "Div", [x, divisor], name_hint=name_hint, dtype=x.dtype, shape=shape
    )
    if is_zero is None or y.dtype is None:
        return quotient, None
    np_dtype = y.dtype.numpy()
    all_bits = -1 if np_dtype.kind == "i" else np.iinfo(np_dtype).max
    no_quotient = ctx.bind_const_for_var(object(), np.asarray(all_bits, dtype=np_dtype))
    quotient = _builder_op(
        ctx,
        "Where",
        [is_zero, no_quotient, quotient],
        name_hint=name_hint,
        dtype=x.dtype,
        shape=shape,
    )
    return quotient, is_zero
