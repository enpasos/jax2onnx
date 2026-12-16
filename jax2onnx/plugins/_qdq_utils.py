# jax2onnx/plugins/_qdq_utils.py

"""Emit ``QuantizeLinear`` and ``DequantizeLinear`` for any quantization library.

The helpers take graph values and ONNX's own parameters: a scalar scale per
tensor, a 1-D scale along ``axis``, or a scale per block of ``block_size`` along
``axis``. A plugin that lowers a library's quantization primitives only has to
translate their operands into that form.

Both nodes take an explicit zero point, although ONNX makes it optional:
without one, ONNX Runtime skips integer fusions and can return wrong results
(see "ONNX Runtime kernel gaps" in the dependency guide).
``zero_point_like`` builds the zero point of a symmetric quantization.

``dense_on_dequantized_kernel`` is the dense layer that engines turn into an
integer kernel; a layer plugin switches to it when ``is_dequantized`` holds for
its kernel.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import onnx_ir as ir

from jax2onnx.converter.dequantize_placement import dequantized_source
from jax2onnx.converter.typing_support import NativeLoweringContext
from jax2onnx.plugins._utils import cast_value_to_dtype

# First opset whose QuantizeLinear and DequantizeLinear schemas both accept the
# type or attribute.
_CODE_DTYPE_SINCE: Final[dict[ir.DataType, int]] = {
    ir.DataType.INT8: 10,
    ir.DataType.UINT8: 10,
    ir.DataType.FLOAT8E4M3FN: 19,
    ir.DataType.FLOAT8E5M2: 19,
    ir.DataType.INT16: 21,
    ir.DataType.UINT16: 21,
    ir.DataType.INT4: 21,
    ir.DataType.UINT4: 21,
    ir.DataType.FLOAT4E2M1: 23,
    ir.DataType.INT2: 25,
    ir.DataType.UINT2: 25,
}
_SCALE_DTYPE_SINCE: Final[dict[ir.DataType, int]] = {
    ir.DataType.FLOAT: 10,
    ir.DataType.FLOAT16: 19,
    ir.DataType.BFLOAT16: 19,
    ir.DataType.FLOAT8E8M0: 24,
}
_AXIS_SINCE: Final[int] = 13
_BLOCK_SIZE_SINCE: Final[int] = 21
# The attribute that sets the arithmetic precision apart from the scale dtype.
_COMPUTE_DTYPE_ATTRIBUTE: Final[dict[str, str]] = {
    "QuantizeLinear": "precision",
    "DequantizeLinear": "output_dtype",
}


def quantize_linear(
    ctx: NativeLoweringContext,
    x: ir.Value,
    scale: ir.Value,
    zero_point: ir.Value,
    *,
    axis: int | None,
    block_size: int | None,
) -> ir.Value:
    """Quantize ``x`` to the dtype of ``zero_point``, saturating to its range."""
    compute_dtype, attributes = _resolve_node(
        ctx, "QuantizeLinear", zero_point.dtype, scale.dtype, axis, block_size
    )
    x = cast_value_to_dtype(ctx, x, compute_dtype, name_hint="quantize_in")
    return ctx.builder.op(
        "QuantizeLinear",
        [x, scale, zero_point],
        attributes,
        output=ir.Value(
            name=ctx.fresh_name("quantized"), type=zero_point.type, shape=x.shape
        ),
    )


def dequantize_linear(
    ctx: NativeLoweringContext,
    codes: ir.Value,
    scale: ir.Value,
    zero_point: ir.Value,
    *,
    axis: int | None,
    block_size: int | None,
    output: ir.Value,
) -> ir.Value:
    """Dequantize ``codes`` into ``output``, whose dtype selects the result type.

    The product is computed in the precision of the scale and then cast. The
    ``output_dtype`` attribute would avoid the cast, but it also lowers the
    precision of the multiplication.
    """
    compute_dtype, attributes = _resolve_node(
        ctx, "DequantizeLinear", codes.dtype, scale.dtype, axis, block_size
    )
    if output.dtype is None:
        raise TypeError("DequantizeLinear needs an output with a known dtype")
    needs_cast = output.dtype != compute_dtype
    dequantized = ctx.builder.op(
        "DequantizeLinear",
        [codes, scale, zero_point],
        attributes,
        output=(
            ir.Value(
                name=ctx.fresh_name("dequantized"),
                type=ir.TensorType(compute_dtype),
                shape=codes.shape,
            )
            if needs_cast
            else output
        ),
    )
    if not needs_cast:
        return dequantized
    return ctx.builder.op(
        "Cast", [dequantized], {"to": int(output.dtype)}, output=output
    )


def is_dequantized(value: ir.Value) -> bool:
    """Whether ``value`` holds ``DequantizeLinear`` results, rearranged or not.

    The optimizer moves layout operators above the ``DequantizeLinear``, which
    then feeds the consumer of ``value`` directly.
    """
    return dequantized_source(value) is not None


def dense_on_dequantized_kernel(
    ctx: NativeLoweringContext,
    x: ir.Value,
    kernel: ir.Value,
    bias: ir.Value | None,
    *,
    kernel_is_out_in: bool,
    output: ir.Value,
) -> ir.Value:
    """Apply a dequantized kernel to the last axis of ``x`` so that engines can fuse it.

    ``kernel`` has the shape ``(in, out)``, or ``(out, in)`` with
    ``kernel_is_out_in``; ``bias`` is a vector.

    ONNX Runtime has no integer kernel for a ``Gemm`` with a float bias, and it
    rewrites ``MatMul`` plus a vector bias into one. The bias is therefore added
    separately, with the rank of the activation. See "ONNX Runtime kernel gaps" in
    the dependency guide.

    A vector is applied as a matrix of one row. ONNX Runtime does the same, but
    with a ``Reshape`` below the quantized activation, which it then fails to
    load from opset 21 (the same guide, on INT8 pairs before layout operators).
    """
    if x.shape is None:
        raise ValueError(f"The rank of the activation {x.name!r} is unknown")
    if len(x.shape) == 1:
        row = ctx.builder.op(
            "Reshape",
            [x, ctx.builder.const_i64(ctx.fresh_name("dense_row_shape"), [1, -1])],
            output=ir.Value(
                name=ctx.fresh_name("dense_row"),
                type=x.type,
                shape=ir.Shape([1, x.shape[0]]),
            ),
        )
        result = dense_on_dequantized_kernel(
            ctx,
            row,
            kernel,
            bias,
            kernel_is_out_in=kernel_is_out_in,
            output=ir.Value(
                name=ctx.fresh_name("dense_row_out"),
                type=output.type,
                shape=None if output.shape is None else ir.Shape([1, *output.shape]),
            ),
        )
        return ctx.builder.op(
            "Reshape",
            [result, ctx.builder.const_i64(ctx.fresh_name("dense_out_shape"), [-1])],
            output=output,
        )
    rank = len(x.shape)
    product = (
        output
        if bias is None
        else ir.Value(
            name=ctx.fresh_name("dense_product"), type=output.type, shape=output.shape
        )
    )
    if rank == 2 and ctx.builder.opset >= 11:  # earlier Gemm requires a bias
        ctx.builder.op(
            "Gemm", [x, kernel], {"transB": int(kernel_is_out_in)}, output=product
        )
    else:
        if kernel_is_out_in:
            kernel = ctx.builder.op(
                "Transpose",
                [kernel],
                {"perm": ir.AttrInt64s("perm", [1, 0])},
                output=ir.Value(
                    name=ctx.fresh_name("dense_kernel"),
                    type=kernel.type,
                    shape=(
                        None if kernel.shape is None else ir.Shape(kernel.shape[::-1])
                    ),
                ),
            )
        ctx.builder.op("MatMul", [x, kernel], output=product)
        if bias is not None and rank > 2:
            bias = ctx.builder.op(
                "Reshape",
                [
                    bias,
                    ctx.builder.const_i64(
                        ctx.fresh_name("dense_bias_shape"), [1] * (rank - 1) + [-1]
                    ),
                ],
                output=ir.Value(name=ctx.fresh_name("dense_bias"), type=bias.type),
            )
    if bias is None:
        return product
    return ctx.builder.op("Add", [product, bias], output=output)


def zero_point_like(
    ctx: NativeLoweringContext, scale_shape: Sequence[int], code_dtype: ir.DataType
) -> ir.Value:
    """Return the constant zero point of a symmetric quantization.

    ``scale_shape`` is the traced shape of the scale. The graph value of a scale
    does not always record it: a loop body receives one that it closes over as
    an input of unknown size.
    """
    return ctx.builder.add_initializer_from_array(
        name=ctx.fresh_name("zero_point"),
        array=np.zeros(tuple(scale_shape), dtype=code_dtype.numpy()),
    )


def _resolve_node(
    ctx: NativeLoweringContext,
    op_type: str,
    code_dtype: ir.DataType | None,
    scale_dtype: ir.DataType | None,
    axis: int | None,
    block_size: int | None,
) -> tuple[ir.DataType, dict[str, int]]:
    """Return the compute dtype and attributes of a node the opset accepts."""
    if code_dtype is None or code_dtype not in _CODE_DTYPE_SINCE:
        raise TypeError(f"{op_type} does not support {code_dtype} codes")
    if scale_dtype is None or scale_dtype not in _SCALE_DTYPE_SINCE:
        raise TypeError(f"{op_type} does not support a {scale_dtype} scale")

    requirements = [
        (_CODE_DTYPE_SINCE[code_dtype], f"{code_dtype} codes"),
        (_SCALE_DTYPE_SINCE[scale_dtype], f"a {scale_dtype} scale"),
    ]
    attributes: dict[str, int] = {}
    if axis is not None:
        attributes["axis"] = axis
        requirements.append((_AXIS_SINCE, "a scale per channel"))
    if block_size is not None:
        attributes["block_size"] = block_size
        requirements.append((_BLOCK_SIZE_SINCE, "a scale per block"))

    compute_dtype = scale_dtype
    if scale_dtype == ir.DataType.FLOAT8E8M0:
        # This format holds scales only; it cannot represent a quotient or product.
        compute_dtype = ir.DataType.FLOAT
        attributes[_COMPUTE_DTYPE_ATTRIBUTE[op_type]] = int(compute_dtype)

    since, feature = max(requirements)
    if ctx.opset < since:
        raise NotImplementedError(
            f"{op_type} with {feature} requires opset {since} or newer; "
            f"got opset {ctx.opset}"
        )
    return compute_dtype, attributes
