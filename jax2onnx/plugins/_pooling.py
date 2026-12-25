# jax2onnx/plugins/_pooling.py

"""Export a pooling layer as one ONNX pool."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import DimInput, _stamp_type_and_shape
from jax2onnx.plugins._paddings import Pads, pad_spatial_axes, pool_supports
from jax2onnx.plugins._utils import cast_value_to_dtype
from jax2onnx.plugins.jax.lax._window_layout import WindowLayout


def is_number(value: Any, number: float) -> bool:
    """Whether ``value`` is ``number``, known during the export."""
    try:
        return bool(np.asarray(value) == number)
    except (TypeError, ValueError):  # A traced value, or more than one.
        return False


def _supports_counted_padding(low: int, high: int, size: int) -> bool:
    # If the zeros count, ONNX Runtime 1.24.1 divides the last windows by too few
    # elements when the end has more of them.
    return 0 <= high <= low < size


def lower_pool(
    ctx: LoweringContextProtocol,
    eqn: JaxprEqn,
    operator: str,
    *,
    name: str,
    spatial_axes: Sequence[int],
    window: Sequence[int],
    strides: Sequence[int],
    padding: str | Pads,
    count_include_pad: bool = True,
    global_operator: str | None = None,
    minimum: bool = False,
    scale: int = 1,
    output_name: str = "out",
) -> None:
    """Pool the operand of ``eqn`` with ``operator``, ``MaxPool`` or ``AveragePool``.

    The window moves along ``spatial_axes``. ``global_operator`` replaces a window that
    covers all of them. ONNX has no minimum pool, so ``minimum`` negates the operand and
    the result of a maximum. ``scale`` is a factor of the result. The names in the graph
    contain ``name`` and ``output_name``.
    """
    (x_var,), (y_var,) = eqn.invars, eqn.outvars
    x_shape: tuple[DimInput, ...] = tuple(x_var.aval.shape)
    y_shape: tuple[DimInput, ...] = tuple(y_var.aval.shape)
    x = ctx.get_value_for_var(x_var, name_hint=ctx.fresh_name("x"))
    y = ctx.get_value_for_var(y_var, name_hint=ctx.fresh_name(output_name))
    assert y.dtype is not None
    x = cast_value_to_dtype(ctx, x, y.dtype, name_hint=f"{name}_cast")
    layout = WindowLayout(ctx, x_shape, spatial_axes, name=name, channels=True)
    pooled_shape = (*layout.shape[:2], *(y_shape[axis] for axis in spatial_axes))

    def emit(
        op_type: str,
        *inputs: ir.Value,
        shape: Sequence[DimInput] = pooled_shape,
        output: ir.Value | None = None,
        **attributes: Any,
    ) -> ir.Value:
        if output is None:
            output = ir.Value(name=ctx.fresh_name(op_type), type=y.type)
            _stamp_type_and_shape(output, tuple(shape))
        value: ir.Value = ctx.builder.op(
            op_type,
            list(inputs),
            {a.name: a for a in ir.convenience.convert_attributes(attributes)},
            output=output,
        )
        return value

    value = layout.enter(x)
    if minimum:
        value = emit("Neg", value, shape=layout.shape)
    averages = operator == "AveragePool"
    counts_zeros = averages and count_include_pad
    padded, attributes = pad_spatial_axes(
        ctx,
        value,
        padding,
        sizes=layout.shape[2:],
        window=window,
        strides=strides,
        dilations=(1,) * len(window),
        supports=_supports_counted_padding if counts_zeros else pool_supports,
        fill=None if averages else np.asarray(-np.inf, y.dtype.numpy()),
    )
    # Without another node behind it, the pool writes the result itself.
    output = y if layout.is_unchanged and not minimum and scale == 1 else None
    if (
        global_operator is not None
        and padded is value
        and not attributes
        and layout.shape[2:] == tuple(window)
        and set(strides) == {1}
    ):
        value = emit(global_operator, value, output=output)
    else:
        if averages:
            attributes["count_include_pad"] = int(count_include_pad)
        value = emit(
            operator,
            padded,
            output=output,
            kernel_shape=window,
            strides=strides,
            **attributes,
        )
    if minimum:
        value = emit("Neg", value)
    if scale != 1:
        factor = ctx.builder.add_initializer_from_scalar(
            name=ctx.fresh_name("pool_sum_scale"),
            value=np.asarray(scale, dtype=y.dtype.numpy()),
        )
        value = emit("Mul", value, factor)
    if output is None:
        value = layout.leave(value, y_shape, y)
    ctx.bind_value_for_var(y_var, value)
