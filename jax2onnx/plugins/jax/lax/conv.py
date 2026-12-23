# jax2onnx/plugins/jax/lax/conv.py

from __future__ import annotations

from itertools import product
from typing import Any, Callable, Sequence, cast

import jax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import definitely_equal_shape
from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._complex_utils import (
    COMPLEX_DTYPES,
    cast_real_tensor,
)
from jax2onnx.plugins._ir_shapes import (
    _ensure_value_metadata,
    _is_static_int,
    _stamp_type_and_shape,
)
from jax2onnx.plugins._post_check_onnx_graph import expect_by_precision
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._index_utils import _builder_op, _const_i64
from jax2onnx.plugins.jax.lax._windows import convolve
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _as_value(value: Any) -> ir.Value:
    return cast(ir.Value, value)


def _require_dtype(value: ir.Value, *, context: str) -> ir.DataType:
    dtype = value.dtype
    if dtype is None:
        raise ValueError(f"{context} requires typed IR input")
    return dtype


def _layout(spec: Sequence[int], leading: str) -> str:
    """Name the axes of an array from the axis numbers in ``spec``.

    ``leading`` names the first two entries: ``NC`` for data, ``OI`` for a kernel.
    The spatial axes follow as ``W``, ``HW`` or ``DHW``.
    """
    layout = [""] * len(spec)
    for name, axis in zip(leading + _spatial_names(len(spec)), spec, strict=True):
        layout[axis] = name
    return "".join(layout)


def _spatial_names(rank: int) -> str:
    return "DHW"[5 - rank :]


def _perm(src_layout: str, dst_layout: str) -> list[int]:
    return [src_layout.index(axis) for axis in dst_layout]


def _flatten_padding(pads: Sequence[Sequence[int]]) -> list[int]:
    befores = [int(before) for before, _ in pads]
    afters = [int(after) for _, after in pads]
    return befores + afters


def _canonical_input_layout(layout: str) -> str:
    return "NC" + _spatial_names(len(layout))


def _canonical_kernel_layout(layout: str, *, is_transpose: bool) -> str:
    return ("IO" if is_transpose else "OI") + _spatial_names(len(layout))


def _flip_spatial_dims(
    ctx: LoweringContextProtocol,
    val: ir.Value,
    shape: tuple[int, ...],
    layout: str,
    name_hint: str,
) -> ir.Value:
    spatial_axes = [i for i, c in enumerate(layout) if c not in "OI"]
    if not spatial_axes:
        return val

    starts = [shape[i] - 1 for i in spatial_axes]
    ends = [-(2**63)] * len(spatial_axes)
    axes = spatial_axes
    steps = [-1] * len(spatial_axes)

    starts_val = ctx.builder.add_initializer_from_array(
        name=ctx.fresh_name(f"{name_hint}_starts"),
        array=np.array(starts, dtype=np.int64),
    )
    ends_val = ctx.builder.add_initializer_from_array(
        name=ctx.fresh_name(f"{name_hint}_ends"),
        array=np.array(ends, dtype=np.int64),
    )
    axes_val = ctx.builder.add_initializer_from_array(
        name=ctx.fresh_name(f"{name_hint}_axes"),
        array=np.array(axes, dtype=np.int64),
    )
    steps_val = ctx.builder.add_initializer_from_array(
        name=ctx.fresh_name(f"{name_hint}_steps"),
        array=np.array(steps, dtype=np.int64),
    )

    flipped = _as_value(
        ctx.builder.Slice(
            val,
            starts_val,
            ends_val,
            axes_val,
            steps_val,
            _outputs=[ctx.fresh_name(name_hint)],
        )
    )
    flipped.type = ir.TensorType(_require_dtype(val, context="conv spatial flip"))
    _stamp_type_and_shape(flipped, shape)
    _ensure_value_metadata(ctx, flipped)
    return flipped


def _transpose_kernel(
    ctx: LoweringContextProtocol,
    val: ir.Value,
    perm: Sequence[int],
    shape: tuple[int, ...],
    name_hint: str,
) -> ir.Value:
    out = _as_value(
        ctx.builder.Transpose(
            val, _outputs=[ctx.fresh_name(name_hint)], perm=list(perm)
        )
    )
    out.type = ir.TensorType(_require_dtype(val, context="conv kernel transpose"))
    _stamp_type_and_shape(out, shape)
    _ensure_value_metadata(ctx, out)
    return out


def _geometry(eqn: Any) -> dict[str, Any]:
    """The parameters of the convolution that decide which elements it combines."""
    params = eqn.params
    spatial = len(params["window_strides"])
    dilation = tuple(params["rhs_dilation"] or (1,) * spatial)
    kernel_shape = eqn.invars[1].aval.shape
    kernel_axes = params["dimension_numbers"][1][2:]
    return {
        "dimension_numbers": params["dimension_numbers"],
        "window_strides": tuple(params["window_strides"]),
        "padding": tuple(tuple(pair) for pair in params["padding"]),
        "lhs_dilation": tuple(params["lhs_dilation"] or (1,) * spatial),
        # There is nothing to spread along an axis on which the kernel has one element.
        "rhs_dilation": tuple(
            1 if kernel_shape[axis] == 1 else size
            for axis, size in zip(kernel_axes, dilation, strict=True)
        ),
        "feature_group_count": params["feature_group_count"],
        "batch_group_count": params["batch_group_count"],
    }


def _crop_and_convolve(lhs: Any, rhs: Any, **geometry: Any) -> Any:
    """Remove the elements that negative padding removes, then convolve.

    The ``pads`` of an ONNX ``Conv`` cannot be negative.
    """
    config = [(0, 0, 0)] * lhs.ndim
    spatial_axes = geometry["dimension_numbers"][0][2:]
    for axis, (low, high) in zip(spatial_axes, geometry["padding"], strict=True):
        config[axis] = (min(low, 0), min(high, 0), 0)
    lhs = jax.lax.pad(lhs, jnp.zeros((), lhs.dtype), config)
    padding = tuple((max(low, 0), max(high, 0)) for low, high in geometry["padding"])
    return jax.lax.conv_general_dilated(lhs, rhs, **{**geometry, "padding": padding})


def _decomposition(eqn: Any) -> Callable[..., Any] | None:
    """The formula for a convolution that has no ONNX operator, or no kernel for it."""
    geometry = _geometry(eqn)
    kernel_shape = eqn.invars[1].aval.shape
    spatial = [kernel_shape[axis] for axis in geometry["dimension_numbers"][1][2:]]
    dilated = any(size != 1 for size in geometry["lhs_dilation"])
    strided = any(size != 1 for size in geometry["window_strides"])
    # Without spatial steps a convolution is an Einsum, see _maybe_pointwise_double_conv.
    is_pointwise = (
        0 < len(spatial) < 3
        and all(size == 1 for size in spatial)
        and not (strided or dilated)
        and not any(any(pair) for pair in geometry["padding"])
        and isinstance(geometry["feature_group_count"], int)
        and geometry["batch_group_count"] == 1
    )
    dtype = eqn.outvars[0].aval.dtype
    if (
        not 1 <= len(spatial) <= 3
        or geometry["batch_group_count"] != 1
        or (dilated and strided)
        or not jnp.issubdtype(dtype, jnp.floating)
        or (dtype == jnp.float64 and not is_pointwise)
    ):
        return convolve
    if not dilated and any(min(pair) < 0 for pair in geometry["padding"]):
        return _crop_and_convolve
    return None


def _maybe_pointwise_double_conv(
    ctx: LoweringContextProtocol,
    lhs: ir.Value,
    rhs: ir.Value,
    attributes: dict[str, object],
    name_hint: str,
) -> ir.Value | None:
    """Use grouped DOUBLE Einsum for a spatially unchanged pointwise Conv."""

    if lhs.dtype != ir.DataType.DOUBLE or rhs.dtype != ir.DataType.DOUBLE:
        return None
    if lhs.shape is None or rhs.shape is None:
        return None
    lhs_shape, rhs_shape = tuple(lhs.shape), tuple(rhs.shape)
    rank = len(lhs_shape)
    equation = {3: "ncw,oc->now", 4: "nchw,oc->nohw"}.get(rank)
    if (
        equation is None
        or len(rhs_shape) != rank
        or any(
            not _is_static_int(dim) or int(cast(int, dim)) != 1 for dim in rhs_shape[2:]
        )
    ):
        return None
    if any(s != 1 for s in cast(Sequence[int], attributes.get("strides", ()))):
        return None
    if any(d != 1 for d in cast(Sequence[int], attributes.get("dilations", ()))):
        return None
    if any(cast(Sequence[int], attributes.get("pads", ()))):
        return None
    # SAME padding is also zero for a unit kernel with unit stride/dilation.
    if attributes.get("auto_pad", "NOTSET") not in (
        "NOTSET",
        "VALID",
        "SAME_UPPER",
        "SAME_LOWER",
    ):
        return None
    channels = (lhs_shape[1], rhs_shape[0], rhs_shape[1])
    if not all(_is_static_int(dim) and int(cast(int, dim)) > 0 for dim in channels):
        return None
    in_channels, out_channels, in_per_group = (int(cast(int, dim)) for dim in channels)
    groups = int(cast(int, attributes.get("group", 1)))
    if groups <= 0 or in_channels != groups * in_per_group or out_channels % groups:
        return None
    out_per_group = out_channels // groups
    spatial_axes = list(range(2, rank))
    output_shape = lhs_shape[:1] + (out_channels,) + lhs_shape[2:]
    kernel = _builder_op(
        ctx,
        "Squeeze",
        [rhs, _const_i64(ctx, spatial_axes, "pointwise_kernel_axes")],
        name_hint="pointwise_kernel",
        dtype=ir.DataType.DOUBLE,
        shape=(out_channels, in_per_group),
    )
    products: list[ir.Value] = []
    for group in range(groups):
        operands: list[ir.Value] = []
        for value, axis, width, shape in (
            (
                lhs,
                1,
                in_per_group,
                lhs_shape[:1] + (in_per_group,) + lhs_shape[2:],
            ),
            (kernel, 0, out_per_group, (out_per_group, in_per_group)),
        ):
            if groups > 1:
                value = _builder_op(
                    ctx,
                    "Slice",
                    [
                        value,
                        _const_i64(ctx, [group * width], "pointwise_start"),
                        _const_i64(ctx, [(group + 1) * width], "pointwise_end"),
                        _const_i64(ctx, [axis], "pointwise_axis"),
                    ],
                    name_hint="pointwise_group",
                    dtype=ir.DataType.DOUBLE,
                    shape=shape,
                )
            operands.append(value)
        products.append(
            _builder_op(
                ctx,
                "Einsum",
                operands,
                name_hint="pointwise_product",
                dtype=ir.DataType.DOUBLE,
                shape=lhs_shape[:1] + (out_per_group,) + lhs_shape[2:],
                attributes={"equation": equation},
            )
        )
    result = products[0]
    if groups > 1:
        result = _builder_op(
            ctx,
            "Concat",
            products,
            name_hint=name_hint,
            dtype=ir.DataType.DOUBLE,
            shape=output_shape,
            attributes={"axis": 1},
        )
    return result


def _check_complex128_grouped_graph(model: Any) -> bool:
    if len(model.graph.input) != 2 or len(model.graph.output) != 1:
        return False
    if any(
        value.type.tensor_type.elem_type != 11
        for value in (*model.graph.input, *model.graph.output)
    ):
        return False
    value_types = {
        value.name: value.type.tensor_type.elem_type
        for value in (*model.graph.input, *model.graph.value_info, *model.graph.output)
    }
    for node in model.graph.node:
        if node.op_type in {"Einsum", "Sub", "Add"}:
            if not node.output or value_types.get(node.output[0]) != 11:
                return False
    return bool(
        EG(
            [
                (
                    "Einsum:1x2x2x2 -> Concat:1x4x2x2 -> "
                    "Sub:1x4x2x2 -> Unsqueeze:1x4x2x2x1 -> Concat:1x4x2x2x2",
                    {"counts": {"Einsum": 8, "Sub": 1, "Add": 1}},
                ),
                "Einsum:1x2x2x2 -> Concat:1x4x2x2 -> "
                "Add:1x4x2x2 -> Unsqueeze:1x4x2x2x1 -> Concat:1x4x2x2x2",
            ],
            must_absent=["Conv", "MatMul", "Cast", "CastLike"],
            no_unused_inputs=True,
        )(model)
    )


def _reshape_kernel(
    ctx: LoweringContextProtocol,
    val: ir.Value,
    shape: tuple[int, ...],
    name_hint: str,
) -> ir.Value:
    shape_val = _const_i64(ctx, list(shape), name_hint=f"{name_hint}_shape")
    out = _as_value(
        ctx.builder.Reshape(val, shape_val, _outputs=[ctx.fresh_name(name_hint)])
    )
    out.type = ir.TensorType(_require_dtype(val, context="conv kernel reshape"))
    _stamp_type_and_shape(out, shape)
    _ensure_value_metadata(ctx, out)
    return out


def _lower_depthwise_with_symbolic_groups(
    ctx: LoweringContextProtocol,
    eqn: Any,
    lhs_val: ir.Value,
    rhs_val: ir.Value,
    lhs_layout: str,
    rhs_layout: str,
    out_layout: str,
) -> None:
    """Lower a depthwise convolution whose group count is not a constant.

    ``jax.vmap`` builds one when the kernel differs per example: it folds the
    batch into the channels, so the group count follows the batch size. ONNX
    ``Conv`` fixes ``group`` in an attribute. With one input and one output
    channel per group, each result element is a sum over the kernel positions
    of an input element times the kernel entry of its channel, so this adds one
    strided ``Slice`` of the padded input per kernel position, scaled by that
    entry.
    """
    lhs_var, rhs_var = eqn.invars[:2]
    out_var = eqn.outvars[0]
    params = eqn.params
    groups = params["feature_group_count"]
    lhs_shape = tuple(lhs_var.aval.shape)
    rhs_shape = tuple(rhs_var.aval.shape)
    out_shape = tuple(out_var.aval.shape)
    input_layout = _canonical_input_layout(lhs_layout)
    kernel_layout = _canonical_kernel_layout(rhs_layout, is_transpose=False)
    input_perm = _perm(lhs_layout, input_layout)
    kernel_perm = _perm(rhs_layout, kernel_layout)
    result_perm = _perm(out_layout, input_layout)
    input_shape = tuple(lhs_shape[i] for i in input_perm)
    kernel_shape = tuple(rhs_shape[i] for i in kernel_perm)
    result_shape = tuple(out_shape[i] for i in result_perm)
    padding = params.get("padding")
    dtype = np.dtype(out_var.aval.dtype)
    if (
        any(int(d) != 1 for d in params.get("lhs_dilation") or ())
        or int(params.get("batch_group_count", 1)) != 1
        or isinstance(padding, str)
        or dtype in COMPLEX_DTYPES
        or not _is_static_int(kernel_shape[1])
        or int(kernel_shape[1]) != 1
        or not definitely_equal_shape((kernel_shape[0], input_shape[1]), (groups,) * 2)
        or not all(_is_static_int(d) for d in (*kernel_shape[2:], *result_shape[2:]))
    ):
        raise NotImplementedError(
            f"conv_general_dilated with feature_group_count={groups} needs a "
            "constant group count, or one real input and output channel per "
            "group with explicit padding, no input dilation and static spatial "
            f"sizes; got lhs {lhs_shape}, rhs {rhs_shape}, padding {padding!r}."
        )
    rank = len(kernel_shape) - 2
    strides = [int(s) for s in params.get("window_strides") or (1,) * rank]
    dilations = [int(d) for d in params.get("rhs_dilation") or (1,) * rank]
    pads = [(int(low), int(high)) for low, high in padding or ((0, 0),) * rank]
    dtype_enum = numpy_dtype_to_ir(dtype)
    spatial_axes = list(range(2, rank + 2))

    def emit(
        op_type: str,
        inputs: list[ir.Value],
        shape: Sequence[Any],
        output: ir.Value | None = None,
        **attributes: ir.Attr,
    ) -> ir.Value:
        if output is None:
            output = ir.Value(name=ctx.fresh_name(f"conv_{op_type.lower()}"))
        output.type = ir.TensorType(dtype_enum)
        _stamp_type_and_shape(output, tuple(shape))
        result = ctx.builder.op(op_type, inputs, attributes, output=output)
        _ensure_value_metadata(ctx, result)
        return result

    def window(
        value: ir.Value,
        starts: list[int],
        ends: list[int],
        steps: list[int],
        shape: Sequence[Any],
    ) -> ir.Value:
        limits = [
            _const_i64(ctx, values, name_hint=f"conv_window_{label}")
            for label, values in (
                ("starts", starts),
                ("ends", ends),
                ("axes", spatial_axes),
                ("steps", steps),
            )
        ]
        return emit("Slice", [value, *limits], shape)

    x = cast_real_tensor(ctx, lhs_val, dtype_enum, name_hint="conv_lhs_cast")
    kernel = cast_real_tensor(ctx, rhs_val, dtype_enum, name_hint="conv_rhs_cast")
    if lhs_layout != input_layout:
        x = emit("Transpose", [x], input_shape, perm=ir.AttrInt64s("perm", input_perm))
    # One kernel entry per channel, along the channel axis of the input.
    channel_first = [kernel_perm[1], kernel_perm[0], *kernel_perm[2:]]
    kernel = emit(
        "Transpose",
        [kernel],
        (1, kernel_shape[0], *kernel_shape[2:]),
        perm=ir.AttrInt64s("perm", channel_first),
    )
    if any(low or high for low, high in pads):
        padded_shape = (
            *input_shape[:2],
            *(
                int(size) + low + high if _is_static_int(size) else None
                for size, (low, high) in zip(input_shape[2:], pads, strict=True)
            ),
        )
        amounts = [0, 0, *(low for low, _ in pads), 0, 0, *(high for _, high in pads)]
        x = emit(
            "Pad",
            [x, _const_i64(ctx, amounts, name_hint="conv_pads")],
            padded_shape,
            mode=ir.AttrString("mode", "constant"),
        )

    sizes = [int(size) for size in kernel_shape[2:]]
    result_sizes = [int(size) for size in result_shape[2:]]
    terms = []
    for position in product(*(range(size) for size in sizes)):
        starts = [index * dilation for index, dilation in zip(position, dilations)]
        ends = [
            start + (size - 1) * stride + 1
            for start, size, stride in zip(starts, result_sizes, strides)
        ]
        entry = window(
            kernel,
            list(position),
            [index + 1 for index in position],
            [1] * rank,
            (1, kernel_shape[0], *(1,) * rank),
        )
        values = window(x, starts, ends, strides, result_shape)
        terms.append((values, entry))

    out_spec = ctx.get_value_for_var(out_var, name_hint=ctx.fresh_name("conv_out"))
    restores_layout = out_layout != input_layout
    last = len(terms) == 1
    products = [
        emit(
            "Mul",
            [values, entry],
            result_shape,
            out_spec if last and not restores_layout else None,
        )
        for values, entry in terms
    ]
    result = products[0]
    if not last:
        result = emit(
            "Sum", products, result_shape, None if restores_layout else out_spec
        )
    if restores_layout:
        result = emit(
            "Transpose",
            [result],
            out_shape,
            out_spec,
            perm=ir.AttrInt64s("perm", _perm(input_layout, out_layout)),
        )
    ctx.bind_value_for_var(out_var, result)


def _conv_transpose_pads(
    pad_pairs: Sequence[Sequence[int]],
    kernel_spatial: Sequence[int],
    rhs_dilation: Sequence[int],
) -> tuple[list[int], list[int], list[int]]:
    """Map lhs-dilated conv padding onto ONNX ``ConvTranspose`` pads.

    JAX pads the dilated input, while ConvTranspose pads crop its full output, so
    ``pad_onnx = k_eff - 1 - pad_jax``. A negative result means JAX pads beyond
    the kernel's reach; those output positions are zeros, so the deficit is
    returned separately (before, after) for an explicit ``Pad`` of the output.
    ``output_padding`` cannot express it in general: ONNX Runtime requires it to
    be smaller than ``max(stride, dilation)``.
    """
    kernel_effective = [
        (int(k) - 1) * int(d) + 1
        for k, d in zip(kernel_spatial, rhs_dilation, strict=True)
    ]
    starts = [
        k - 1 - int(lo) for k, (lo, _) in zip(kernel_effective, pad_pairs, strict=True)
    ]
    ends = [
        k - 1 - int(hi) for k, (_, hi) in zip(kernel_effective, pad_pairs, strict=True)
    ]
    onnx_pads = [max(p, 0) for p in starts + ends]
    return onnx_pads, [max(-p, 0) for p in starts], [max(-p, 0) for p in ends]


def _conv_transpose_kernel(
    ctx: LoweringContextProtocol,
    val: ir.Value,
    shape: tuple[int, ...],
    layout: str,
    groups: int,
) -> ir.Value:
    """Turn an lhs-dilated conv kernel into an ONNX ``ConvTranspose`` weight.

    ``conv_general_dilated`` correlates the dilated input with an ``(O, I/g, *k)``
    kernel; ConvTranspose scatters with an ``(I, O/g, *k)`` weight. The
    equivalent weight is the spatially flipped kernel with input and output
    channels swapped within each feature group.
    """
    kernel = _flip_spatial_dims(ctx, val, shape, layout, "conv_rhs_transpose")
    target_layout = _canonical_kernel_layout(layout, is_transpose=True)
    if groups == 1:
        perm = _perm(layout, target_layout)
        return _transpose_kernel(
            ctx,
            kernel,
            perm,
            tuple(shape[i] for i in perm),
            f"conv_rhs_{target_layout.lower()}",
        )

    if not all(_is_static_int(dim) for dim in shape):
        raise NotImplementedError(
            f"Grouped transposed convolution requires a static kernel shape; got {shape}."
        )
    oi_layout = _canonical_kernel_layout(layout, is_transpose=False)
    perm = _perm(layout, oi_layout)
    out_channels, in_per_group, *spatial = (int(shape[i]) for i in perm)
    if layout != oi_layout:
        kernel = _transpose_kernel(
            ctx,
            kernel,
            perm,
            (out_channels, in_per_group, *spatial),
            f"conv_rhs_{oi_layout.lower()}",
        )
    out_per_group = out_channels // groups
    kernel = _reshape_kernel(
        ctx,
        kernel,
        (groups, out_per_group, in_per_group, *spatial),
        "conv_rhs_grouped",
    )
    swap = [0, 2, 1, *range(3, 3 + len(spatial))]
    kernel = _transpose_kernel(
        ctx,
        kernel,
        swap,
        (groups, in_per_group, out_per_group, *spatial),
        "conv_rhs_group_swap",
    )
    return _reshape_kernel(
        ctx,
        kernel,
        (groups * in_per_group, out_per_group, *spatial),
        f"conv_rhs_{target_layout.lower()}",
    )


@register_native_primitive(
    jaxpr_primitive=jax.lax.conv_general_dilated_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.conv.html",
    onnx=[
        {
            "component": "Conv",
            "doc": "https://onnx.ai/onnx/operators/onnx__Conv.html",
        },
        {
            "component": "Einsum",
            "doc": "https://onnx.ai/onnx/operators/onnx__Einsum.html",
        },
        {
            "component": "ConvTranspose",
            "doc": "https://onnx.ai/onnx/operators/onnx__ConvTranspose.html",
        },
        {
            "component": "Pad",
            "doc": "https://onnx.ai/onnx/operators/onnx__Pad.html",
        },
    ],
    since="0.2.0",
    context="primitives.lax",
    component="conv",
    testcases=[
        {
            "testcase": "conv",
            "callable": lambda x, w: jax.lax.conv(
                x, w, window_strides=(1, 1), padding="VALID"
            ),
            "input_shapes": [(1, 2, 3, 3), (1, 2, 2, 2)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Conv:1x1x2x2"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv2",
            "callable": lambda x, w: jax.lax.conv_general_dilated(
                x,
                w,
                window_strides=(1, 1),
                padding="VALID",
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            ),
            "input_shapes": [(1, 3, 3, 2), (2, 2, 2, 1)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Transpose:1x2x3x3 -> Conv:1x1x2x2 -> Transpose:1x2x2x1"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv_nchw",
            "callable": lambda x, w: jax.lax.conv(
                x, w, window_strides=(1, 1), padding="VALID"
            ),
            "input_shapes": [(1, 2, 5, 5), (3, 2, 3, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Conv:1x3x3x3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv_general_dilated_1d",
            "callable": lambda x, w: jax.lax.conv_general_dilated(
                x,
                w,
                window_strides=(1,),
                padding="VALID",
                dimension_numbers=("NCW", "OIW", "NCW"),
            ),
            "input_values": [
                np.array([[[1.0, 2.0, 3.0, 4.0]]], dtype=np.float32),
                np.array([[[0.5, -1.0]]], dtype=np.float32),
            ],
            "expected_output_shapes": [(1, 1, 3)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                [
                    {"path": "Conv", "counts": {"Conv": 1}},
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv_nhwc",
            "callable": lambda x, w: jax.lax.conv_general_dilated(
                x,
                w,
                window_strides=(1, 1),
                padding="SAME",
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            ),
            "input_shapes": [(1, 5, 5, 3), (3, 3, 3, 4)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Transpose:1x3x5x5 -> Conv:1x4x5x5 -> Transpose:1x5x5x4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv_general_dilated_nhwc_output",
            "callable": lambda x, k: jax.lax.conv_general_dilated(
                x,
                k,
                window_strides=(1, 1),
                padding="SAME",
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            ),
            "input_values": [
                np.ones((1, 5, 5, 3), dtype=np.float32),
                np.ones((2, 2, 3, 4), dtype=np.float32),
            ],
            "expected_output_shapes": [(1, 5, 5, 4)],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                ["Transpose:1x3x5x5 -> Conv:1x4x5x5 -> Transpose:1x5x5x4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv_complex64",
            "callable": lambda x, w: jax.lax.conv(
                x, w, window_strides=(1, 1), padding="VALID"
            ),
            "input_values": [
                np.array(
                    [[[[1.0 + 0.5j, -0.25 + 1.0j], [0.75 - 0.5j, 1.5 + 0.25j]]]],
                    dtype=np.complex64,
                ),
                np.array(
                    [[[[0.5 - 1.0j, 1.0 + 0.75j], [-0.75 + 0.5j, 0.25 - 1.5j]]]],
                    dtype=np.complex64,
                ),
            ],
            "expected_output_dtypes": [np.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                [
                    {"path": "Conv", "counts": {"Conv": 4}},
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv_complex64_nhwc",
            "callable": lambda x, w: jax.lax.conv_general_dilated(
                x,
                w,
                window_strides=(1, 1),
                padding="VALID",
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            ),
            "input_values": [
                np.array(
                    [
                        [
                            [1.0 + 0.5j, -0.25 + 0.75j],
                            [0.5 - 1.0j, 1.25 + 0.25j],
                        ],
                        [
                            [-0.5 + 0.5j, 0.75 - 0.25j],
                            [1.5 + 0.75j, -1.0 + 0.5j],
                        ],
                    ],
                    dtype=np.complex64,
                ).reshape(1, 2, 2, 2),
                np.array(
                    [
                        0.5 - 0.5j,
                        0.75 + 0.25j,
                        1.0 + 0.5j,
                        -0.25 + 1.0j,
                    ],
                    dtype=np.complex64,
                ).reshape(1, 1, 2, 2),
            ],
            "expected_output_dtypes": [np.float32],
            "run_only_f32_variant": True,
            "post_check_onnx_graph": EG(
                [
                    {"path": "Conv", "counts": {"Conv": 4}},
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv_complex128_grouped",
            "callable": lambda x, w: jax.lax.conv_general_dilated(
                x,
                w,
                window_strides=(1, 1),
                padding="VALID",
                feature_group_count=2,
            ),
            "input_values": [
                np.array(
                    [
                        1.0 + 0.5j,
                        -0.75 + 0.25j,
                        0.5 - 1.25j,
                        1.25 + 0.75j,
                        0.75 + 0.5j,
                        -0.25 - 0.5j,
                        1.0 + 0.25j,
                        -1.5 + 1.0j,
                        -0.5 + 1.5j,
                        0.25 - 0.75j,
                        0.5 + 0.5j,
                        -0.25 + 1.0j,
                        1.5 - 0.5j,
                        -1.0 + 0.5j,
                        0.75 + 0.25j,
                        0.5 - 1.5j,
                    ],
                    dtype=np.complex128,
                ).reshape(1, 4, 2, 2),
                np.array(
                    [
                        0.5 + 0.75j,
                        -0.25 + 0.5j,
                        1.0 - 0.5j,
                        0.75 + 1.0j,
                        -0.5 + 0.25j,
                        1.25 - 0.75j,
                        0.5 + 1.25j,
                        -0.75 + 0.5j,
                    ],
                    dtype=np.complex128,
                ).reshape(4, 2, 1, 1),
            ],
            "expected_output_dtypes": [np.float64],
            "run_only_f64_variant": True,
            "post_check_onnx_graph": _check_complex128_grouped_graph,
        },
        {
            "testcase": "conv_transpose_lhs_dilation_nchw",
            "callable": lambda x, w: jax.lax.conv_general_dilated(
                x,
                w,
                window_strides=(1, 1),
                padding=((1, 1), (1, 1)),
                lhs_dilation=(2, 2),
            ),
            "input_shapes": [(1, 4, 2, 3), (4, 4, 2, 2)],
            "run_only_f32_variant": True,
            "check_deployment_readiness_report": True,
            "post_check_onnx_graph": EG(
                [("ConvTranspose:1x4x4x6", {"counts": {"ConvTranspose": 1}})],
                must_absent=["Conv", "Pad"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv_transpose_nhwc_same",
            "callable": lambda x, w: jax.lax.conv_transpose(
                x,
                w,
                strides=(2, 2),
                padding="SAME",
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            ),
            "input_shapes": [(1, 3, 5, 4), (3, 3, 4, 6)],
            "run_only_f32_variant": True,
            "check_deployment_readiness_report": True,
            "post_check_onnx_graph": EG(
                [
                    "Transpose:1x4x3x5 -> ConvTranspose:1x6x6x10 -> "
                    "Transpose:1x6x10x6"
                ],
                must_absent=["Pad"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv_transpose_valid_stride_gt_kernel",
            "callable": lambda x, w: jax.lax.conv_transpose(
                x,
                w,
                strides=(3, 3),
                padding="VALID",
                dimension_numbers=("NCHW", "OIHW", "NCHW"),
            ),
            "input_shapes": [(1, 2, 3, 3), (3, 2, 2, 2)],
            "run_only_f32_variant": True,
            "check_deployment_readiness_report": True,
            "post_check_onnx_graph": EG(
                [
                    (
                        "ConvTranspose:1x3x8x8 -> Pad:1x3x9x9",
                        {"inputs": {1: {"const": [0, 0, 0, 0, 0, 0, 1, 1]}}},
                    )
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv_transpose_valid_stride_gt_kernel_dynamic",
            "callable": lambda x, w: jax.lax.conv_transpose(
                x,
                w,
                strides=(3, 3),
                padding="VALID",
                dimension_numbers=("NCHW", "OIHW", "NCHW"),
            ),
            "input_shapes": [("B", 2, 3, 3), (3, 2, 2, 2)],
            "run_only_f32_variant": True,
            "check_deployment_readiness_report": True,
            "post_check_onnx_graph": EG(
                ["ConvTranspose:Bx3x8x8 -> Pad:Bx3x9x9"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv_transpose_1d_leading_output_pad",
            "callable": lambda x, w: jax.lax.conv_general_dilated(
                x,
                w,
                window_strides=(1,),
                padding=((3, 0),),
                lhs_dilation=(2,),
            ),
            "input_shapes": [(1, 2, 4), (3, 2, 2)],
            "run_only_f32_variant": True,
            "check_deployment_readiness_report": True,
            "post_check_onnx_graph": EG(
                [
                    (
                        "ConvTranspose:1x3x7 -> Pad:1x3x9",
                        {"inputs": {1: {"const": [0, 0, 2, 0, 0, 0]}}},
                    )
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv_transpose_grouped",
            "callable": lambda x, w: jax.lax.conv_general_dilated(
                x,
                w,
                window_strides=(1, 1),
                padding=((1, 2), (1, 2)),
                lhs_dilation=(2, 2),
                feature_group_count=2,
            ),
            "input_shapes": [(1, 4, 3, 3), (6, 2, 3, 3)],
            "run_only_f32_variant": True,
            "check_deployment_readiness_report": True,
            "post_check_onnx_graph": EG(
                [
                    "Slice:6x2x3x3 -> Reshape:2x3x2x3x3 -> Transpose:2x2x3x3x3 -> "
                    "Reshape:4x3x3x3 -> ConvTranspose:1x6x6x6"
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv_transpose_grouped_nhwc",
            "callable": lambda x, w: jax.lax.conv_general_dilated(
                x,
                w,
                window_strides=(1, 1),
                padding=((1, 2), (1, 2)),
                lhs_dilation=(2, 2),
                feature_group_count=2,
                dimension_numbers=("NHWC", "HWIO", "NHWC"),
            ),
            "input_shapes": [(1, 3, 3, 4), (3, 3, 2, 6)],
            "run_only_f32_variant": True,
            "check_deployment_readiness_report": True,
            "post_check_onnx_graph": EG(
                [
                    (
                        "Transpose:1x4x3x3 -> ConvTranspose:1x6x6x6 -> "
                        "Transpose:1x6x6x6",
                        {"counts": {"Reshape": 2, "Transpose": 4}},
                    )
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv_transpose_asymmetric",
            "callable": lambda x, w: jax.lax.conv_general_dilated(
                x,
                w,
                window_strides=(1, 1),
                padding=((0, 1), (2, 1)),
                lhs_dilation=(2, 3),
                rhs_dilation=(1, 2),
            ),
            "input_shapes": [(1, 2, 3, 4), (3, 2, 2, 3)],
            "run_only_f32_variant": True,
            "check_deployment_readiness_report": True,
            "post_check_onnx_graph": EG(
                ["ConvTranspose:1x3x5x9"],
                must_absent=["Pad"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "conv_vmap_depthwise_kernel_per_example",
            "callable": lambda x, kernels: jax.vmap(
                lambda image, kernel: jax.lax.conv_general_dilated(
                    image[None],
                    kernel,
                    window_strides=(1, 1),
                    padding=((1, 1), (1, 1)),
                    dimension_numbers=("NCHW", "HWIO", "NCHW"),
                    feature_group_count=4,
                )[0]
            )(x, kernels),
            "input_shapes": [("B", 4, 6, 6), ("B", 3, 3, 1, 4)],
            "run_only_dynamic": True,
            "post_check_onnx_graph": expect_by_precision(
                EG(
                    [
                        {
                            "path": "Pad -> Slice -> Mul -> Sum",
                            "counts": {"Slice": 18, "Sum": 1},
                        }
                    ],
                    symbols={"B": None},
                    must_absent=["Conv"],
                    no_unused_inputs=True,
                ),
                EG(
                    ["Pad -> Gather -> Pad -> Gather -> Einsum"],
                    symbols={"B": None},
                    must_absent=["Conv"],
                    no_unused_inputs=True,
                ),
            ),
        },
        {
            "testcase": "conv_vmap_depthwise_kernel_per_example_strided_nhwc",
            "callable": lambda x, kernels: jax.vmap(
                lambda image, kernel: jax.lax.conv_general_dilated(
                    image[None],
                    kernel,
                    window_strides=(2, 1),
                    padding=((0, 1), (2, 0)),
                    rhs_dilation=(1, 2),
                    dimension_numbers=("NHWC", "OIHW", "NHWC"),
                    feature_group_count=3,
                )[0]
            )(x, kernels),
            "input_shapes": [("B", 7, 8, 3), ("B", 3, 1, 2, 3)],
            "run_only_dynamic": True,
            "post_check_onnx_graph": expect_by_precision(
                EG(
                    [
                        {
                            "path": "Pad -> Slice -> Mul -> Sum",
                            "counts": {"Slice": 12, "Sum": 1},
                        }
                    ],
                    symbols={"B": None},
                    must_absent=["Conv"],
                    no_unused_inputs=True,
                ),
                EG(
                    ["Pad -> Gather -> Pad -> Gather -> Einsum"],
                    symbols={"B": None},
                    must_absent=["Conv"],
                    no_unused_inputs=True,
                ),
            ),
        },
    ],
)
class ConvGeneralDilatedPlugin(PrimitiveLeafPlugin):
    """Lower ``lax.conv_general_dilated`` to ONNX ``Conv``, or to ``ConvTranspose``
    when the input is dilated (``lhs_dilation > 1``)."""

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        lhs_var, rhs_var = eqn.invars[:2]
        out_var = eqn.outvars[0]

        params = getattr(eqn, "params", {})
        dimension_numbers = params.get("dimension_numbers")
        if dimension_numbers is None:
            raise ValueError("conv_general_dilated missing dimension_numbers")

        decomposition = _decomposition(eqn)
        if decomposition is not None:
            lower_decomposition(ctx, eqn, decomposition, **_geometry(eqn))
            return

        lhs_spec, rhs_spec, out_spec = dimension_numbers
        lhs_layout = _layout(lhs_spec, "NC")
        rhs_layout = _layout(rhs_spec, "OI")
        out_layout = _layout(out_spec, "NC")

        lhs_val = ctx.get_value_for_var(lhs_var, name_hint=ctx.fresh_name("conv_lhs"))
        rhs_val = ctx.get_value_for_var(rhs_var, name_hint=ctx.fresh_name("conv_rhs"))
        out_spec = ctx.get_value_for_var(out_var, name_hint=ctx.fresh_name("conv_out"))

        lhs_shape = tuple(getattr(lhs_var.aval, "shape", ()))
        rhs_shape = tuple(getattr(rhs_var.aval, "shape", ()))
        out_shape = tuple(getattr(out_var.aval, "shape", ()))

        strides = [int(s) for s in params.get("window_strides", (1, 1))]
        lhs_dilation = [int(d) for d in params.get("lhs_dilation") or ()]
        # lhs (input) dilation is a transposed convolution: ONNX ConvTranspose
        # strides are the input dilation, and the window stride is 1.
        is_transpose = any(d != 1 for d in lhs_dilation)
        op_type = "ConvTranspose" if is_transpose else "Conv"
        target_input_layout = _canonical_input_layout(lhs_layout)
        target_kernel_layout = _canonical_kernel_layout(
            rhs_layout, is_transpose=is_transpose
        )

        conv_kwargs: dict[str, object] = {
            "strides": lhs_dilation if is_transpose else strides
        }
        rhs_dilation = [int(d) for d in _geometry(eqn)["rhs_dilation"]]
        conv_kwargs["dilations"] = rhs_dilation
        feature_group_count = params.get("feature_group_count", 1)
        if not _is_static_int(feature_group_count):
            _lower_depthwise_with_symbolic_groups(
                ctx, eqn, lhs_val, rhs_val, lhs_layout, rhs_layout, out_layout
            )
            return
        groups = int(feature_group_count)
        if groups != 1:
            conv_kwargs["group"] = groups

        # Per-axis zeros padded around a ConvTranspose output when JAX pads the
        # dilated input beyond the kernel's reach (see _conv_transpose_pads).
        output_pad_before: list[int] = []
        output_pad_after: list[int] = []

        padding = params.get("padding", "VALID")
        if isinstance(padding, str):
            if is_transpose:
                raise NotImplementedError(
                    "Transposed conv_general_dilated requires explicit (low, high) "
                    f"padding pairs; got {padding!r}."
                )
            pad_mode = padding.upper()
            if pad_mode in ("SAME", "SAME_UPPER"):
                conv_kwargs["auto_pad"] = "SAME_UPPER"
            elif pad_mode == "VALID":
                num_spatial = max(len(lhs_shape) - 2, 0)
                conv_kwargs["pads"] = [0] * (2 * num_spatial)
            else:
                raise NotImplementedError(f"Unsupported padding mode {padding}")
        else:
            num_spatial = max(len(lhs_shape) - 2, 0)
            if padding is None:
                pad_pairs: Sequence[Sequence[int]] = tuple(
                    (0, 0) for _ in range(num_spatial)
                )
            else:
                if not isinstance(padding, Sequence):
                    raise TypeError(f"Unsupported padding spec type: {type(padding)!r}")
                padding_seq = tuple(padding)
                if not padding_seq:
                    pad_pairs = tuple((0, 0) for _ in range(num_spatial))
                else:
                    first_entry = padding_seq[0]
                    if not isinstance(first_entry, Sequence):
                        raise NotImplementedError(
                            "Expected padding as sequence of (low, high) pairs"
                        )
                    pad_pairs = cast(Sequence[Sequence[int]], padding_seq)
            if is_transpose:
                kernel_spatial = [
                    rhs_shape[i] for i, c in enumerate(rhs_layout) if c not in "OI"
                ]
                (
                    conv_kwargs["pads"],
                    output_pad_before,
                    output_pad_after,
                ) = _conv_transpose_pads(
                    pad_pairs,
                    kernel_spatial,
                    rhs_dilation or [1] * len(kernel_spatial),
                )
            else:
                conv_kwargs["pads"] = _flatten_padding(pad_pairs)

        conv_dtype_enum = numpy_dtype_to_ir(out_var.aval.dtype)

        canonical_input = lhs_val
        if lhs_layout != target_input_layout:
            perm = _perm(lhs_layout, target_input_layout)
            transposed = _as_value(
                ctx.builder.Transpose(
                    lhs_val,
                    _outputs=[
                        ctx.fresh_name(f"conv_lhs_{target_input_layout.lower()}")
                    ],
                    perm=perm,
                )
            )
            lhs_dtype = getattr(getattr(lhs_val, "type", None), "dtype", None)
            if lhs_dtype is not None:
                transposed.type = ir.TensorType(lhs_dtype)
            _stamp_type_and_shape(transposed, tuple(lhs_shape[i] for i in perm))
            _ensure_value_metadata(ctx, transposed)
            canonical_input = transposed

        canonical_kernel = rhs_val
        if is_transpose:
            canonical_kernel = _conv_transpose_kernel(
                ctx, rhs_val, rhs_shape, rhs_layout, groups
            )
        elif rhs_layout != target_kernel_layout:
            perm = _perm(rhs_layout, target_kernel_layout)
            transposed = _as_value(
                ctx.builder.Transpose(
                    rhs_val,
                    _outputs=[
                        ctx.fresh_name(f"conv_rhs_{target_kernel_layout.lower()}")
                    ],
                    perm=perm,
                )
            )
            rhs_dtype = getattr(getattr(rhs_val, "type", None), "dtype", None)
            if rhs_dtype is not None:
                transposed.type = ir.TensorType(rhs_dtype)
            _stamp_type_and_shape(transposed, tuple(rhs_shape[i] for i in perm))
            _ensure_value_metadata(ctx, transposed)
            canonical_kernel = transposed

        need_output_transpose = out_layout != target_input_layout
        perm_to_nchw: Sequence[int] | None = (
            _perm(out_layout, target_input_layout) if need_output_transpose else None
        )

        canonical_input = cast_real_tensor(
            ctx, canonical_input, conv_dtype_enum, name_hint="conv_lhs_cast"
        )
        canonical_kernel = cast_real_tensor(
            ctx, canonical_kernel, conv_dtype_enum, name_hint="conv_rhs_cast"
        )

        need_output_pad = any(output_pad_before) or any(output_pad_after)
        conv_output_name = (
            ctx.fresh_name(f"conv_out_{target_input_layout.lower()}")
            if need_output_transpose or need_output_pad
            else (getattr(out_spec, "name", None) or ctx.fresh_name(op_type))
        )
        if op_type == "ConvTranspose":
            conv_result = _as_value(
                ctx.builder.ConvTranspose(
                    canonical_input,
                    canonical_kernel,
                    _outputs=[conv_output_name],
                    **conv_kwargs,
                )
            )
        else:
            pointwise_result = _maybe_pointwise_double_conv(
                ctx, canonical_input, canonical_kernel, conv_kwargs, conv_output_name
            )
            if pointwise_result is None:
                conv_result = _as_value(
                    ctx.builder.Conv(
                        canonical_input,
                        canonical_kernel,
                        _outputs=[conv_output_name],
                        **conv_kwargs,
                    )
                )
            else:
                conv_result = pointwise_result

        if need_output_transpose:
            assert perm_to_nchw is not None
            conv_shape_intermediate = tuple(out_shape[i] for i in perm_to_nchw)
        else:
            conv_shape_intermediate = tuple(out_shape)
        conv_result.type = ir.TensorType(conv_dtype_enum)

        if need_output_pad:
            spatial_pads = zip(output_pad_before, output_pad_after, strict=True)
            pad_totals = [0, 0, *(before + after for before, after in spatial_pads)]
            unpadded_shape = tuple(
                dim if not pad else int(dim) - pad if _is_static_int(dim) else None
                for dim, pad in zip(conv_shape_intermediate, pad_totals, strict=True)
            )
            _stamp_type_and_shape(conv_result, unpadded_shape)
            _ensure_value_metadata(ctx, conv_result)
            pads_val = _const_i64(
                ctx,
                [0, 0, *output_pad_before, 0, 0, *output_pad_after],
                name_hint="conv_transpose_output_pads",
            )
            padded_name = (
                ctx.fresh_name(f"conv_out_{target_input_layout.lower()}_padded")
                if need_output_transpose
                else (getattr(out_spec, "name", None) or ctx.fresh_name("Pad"))
            )
            conv_result = _as_value(
                ctx.builder.Pad(
                    conv_result, pads_val, mode="constant", _outputs=[padded_name]
                )
            )
            conv_result.type = ir.TensorType(conv_dtype_enum)

        _stamp_type_and_shape(conv_result, conv_shape_intermediate)
        _ensure_value_metadata(ctx, conv_result)

        if need_output_transpose:
            perm_back = _perm(target_input_layout, out_layout)
            final_name = getattr(out_spec, "name", None) or ctx.fresh_name("conv_out")
            final_val = _as_value(
                ctx.builder.Transpose(
                    conv_result,
                    _outputs=[final_name],
                    perm=perm_back,
                )
            )
            final_val.type = ir.TensorType(conv_dtype_enum)
            _stamp_type_and_shape(final_val, out_shape)
            _ensure_value_metadata(ctx, final_val)
            ctx.bind_value_for_var(out_var, final_val)
        else:
            ctx.bind_value_for_var(out_var, conv_result)
