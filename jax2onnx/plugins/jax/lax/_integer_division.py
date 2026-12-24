# jax2onnx/plugins/jax/lax/_integer_division.py

"""Integer division with the results that JAX defines for every divisor."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import onnx_ir as ir

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins.jax.lax._index_utils import _builder_op


def _constant(value: ir.Value | None, depth: int = 4) -> np.ndarray | None:
    """The integers in ``value`` if they are the same in every run."""
    # A graph input keeps its default only until the caller overrides it.
    if value is None or value.is_graph_input():
        return None
    tensor = ir.convenience.get_const_tensor(value)
    if tensor is not None:
        numbers = np.asarray(tensor.numpy())
        return numbers if numbers.dtype.kind in "iub" else None
    # JAX converts the 3 in ``x // 3`` to the type of ``x``. For ``x % 3``, it
    # also replaces a zero divisor by one.
    node, dtype = value.producer(), value.dtype
    if node is None or node.domain or dtype is None or depth == 0:
        return None
    if node.op_type not in {"Cast", "Identity", "Equal", "Where"}:
        return None
    operands: list[np.ndarray] = []
    for operand in node.inputs:
        known = _constant(operand, depth - 1)
        if known is None:
            return None
        operands.append(known)
    result: np.ndarray
    if node.op_type == "Where":
        result = np.where(*operands)
    elif node.op_type == "Equal":
        result = np.equal(*operands)
    else:
        result = operands[0].astype(dtype.numpy())
    return result


def _may_contain(value: ir.Value, number: int) -> bool:
    """Whether ``value`` can contain ``number`` when the model runs."""
    constant = _constant(value)
    return constant is None or bool(np.any(constant == number))


def _logical(
    ctx: LoweringContextProtocol,
    op_type: str,
    inputs: tuple[ir.Value, ir.Value],
    *,
    name_hint: str,
    shape: tuple[Any, ...],
) -> ir.Value:
    return _builder_op(
        ctx, op_type, inputs, name_hint=name_hint, dtype=ir.DataType.BOOL, shape=shape
    )


def safe_divisor(
    ctx: LoweringContextProtocol,
    x: ir.Value,
    y: ir.Value,
    *,
    shape: tuple[Any, ...],
    x_shape: tuple[Any, ...],
    y_shape: tuple[Any, ...],
) -> tuple[ir.Value, ir.Value | None]:
    """Replace the divisors that ONNX Runtime cannot handle by one.

    It reports an error for a zero divisor. The quotient of the smallest integer
    and -1 does not fit the type, and x86 processors end the whole process. JAX
    returns the smallest integer again, which is also the quotient by one.

    The second result marks the zero divisors, or is None if there cannot be any.
    """
    dtype = y.dtype
    if dtype is None:
        raise TypeError("Integer division needs operands of a known type")
    np_dtype = dtype.numpy()
    limits = jnp.iinfo(np_dtype)
    smallest = int(limits.min)

    def constant(number: int) -> ir.Value:
        return ctx.bind_const_for_var(object(), np.asarray(number, dtype=np_dtype))

    is_zero: ir.Value | None = None
    if _may_contain(y, 0):
        is_zero = _logical(
            ctx,
            "Equal",
            (y, constant(0)),
            name_hint="divisor_is_zero",
            shape=y_shape,
        )
    replaced, divisor_shape = is_zero, y_shape
    # ONNX Runtime divides smaller types in 32 bits, where every quotient fits.
    if (
        smallest < 0
        and limits.bits >= 32
        and _may_contain(x, smallest)
        and _may_contain(y, -1)
    ):
        is_smallest = _logical(
            ctx,
            "Equal",
            (x, constant(smallest)),
            name_hint="dividend_is_smallest",
            shape=x_shape,
        )
        is_minus_one = _logical(
            ctx,
            "Equal",
            (y, constant(-1)),
            name_hint="divisor_is_minus_one",
            shape=y_shape,
        )
        overflows = _logical(
            ctx,
            "And",
            (is_smallest, is_minus_one),
            name_hint="quotient_overflows",
            shape=shape,
        )
        divisor_shape = shape
        replaced = (
            overflows
            if is_zero is None
            else _logical(
                ctx,
                "Or",
                (is_zero, overflows),
                name_hint="divisor_is_replaced",
                shape=shape,
            )
        )
    if replaced is None:
        return y, None
    divisor = _builder_op(
        ctx,
        "Where",
        [replaced, constant(1), y],
        name_hint="safe_divisor",
        dtype=dtype,
        shape=divisor_shape,
    )
    return divisor, is_zero


def truncated_quotient(
    ctx: LoweringContextProtocol,
    x: ir.Value,
    y: ir.Value,
    *,
    shape: tuple[Any, ...],
    x_shape: tuple[Any, ...],
    y_shape: tuple[Any, ...],
    name_hint: str,
) -> tuple[ir.Value, ir.Value | None]:
    """Divide integers of one type and round toward zero.

    For a zero divisor JAX continues with all bits set, a value that programs
    often discard with ``jnp.where``. The second result marks these places, or
    is None if there cannot be any.
    """
    divisor, is_zero = safe_divisor(
        ctx, x, y, shape=shape, x_shape=x_shape, y_shape=y_shape
    )
    quotient = _builder_op(
        ctx, "Div", [x, divisor], name_hint=name_hint, dtype=x.dtype, shape=shape
    )
    if is_zero is None or y.dtype is None:
        return quotient, None
    limits = jnp.iinfo(y.dtype.numpy())
    no_quotient = ctx.bind_const_for_var(
        object(),
        np.asarray(-1 if limits.min < 0 else limits.max, dtype=y.dtype.numpy()),
    )
    quotient = _builder_op(
        ctx,
        "Where",
        [is_zero, no_quotient, quotient],
        name_hint=name_hint,
        dtype=x.dtype,
        shape=shape,
    )
    return quotient, is_zero
