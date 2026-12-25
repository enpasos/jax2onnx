# jax2onnx/plugins/jax/lax/reduce_window_sum.py

from __future__ import annotations

from typing import Any, Sequence, cast

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir

from jax2onnx.ir_utils import numpy_dtype_to_ir
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import (
    DimInput,
    _ensure_value_metadata,
    _stamp_type_and_shape,
    _is_static_int,
)
from jax2onnx.plugins._paddings import is_known, pad_spatial_axes
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._index_utils import (
    _builder_op,
    _const_i64,
    _gather_int_scalar,
    _shape_of,
)
from jax2onnx.plugins.jax.lax._window_layout import WindowLayout, moving_axes
from jax2onnx.plugins.jax.lax._windows import window_sum
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def reduce_window_sum(
    operand: jax.Array,
    *,
    window_dimensions: Sequence[int],
    window_strides: Sequence[int] | None = None,
    padding: Sequence[tuple[int, int]] | None = None,
    base_dilation: Sequence[int] | None = None,
    window_dilation: Sequence[int] | None = None,
) -> jax.Array:
    """Bind the reduce_window_sum primitive without touching private JAX APIs."""
    dims = tuple(int(d) for d in window_dimensions)
    if window_strides is None:
        window_strides = (1,) * len(dims)
    if padding is None:
        padding = tuple((0, 0) for _ in dims)
    if base_dilation is None:
        base_dilation = (1,) * len(dims)
    if window_dilation is None:
        window_dilation = (1,) * len(dims)
    pad_pairs = tuple(tuple(int(p) for p in pair) for pair in padding)
    return lax.reduce_window_sum_p.bind(
        operand,
        window_dimensions=dims,
        window_strides=tuple(int(s) for s in window_strides),
        padding=pad_pairs,
        base_dilation=tuple(int(d) for d in base_dilation),
        window_dilation=tuple(int(d) for d in window_dilation),
    )


def _normalize_int_tuple(
    values: Sequence[int | np.integer], name: str
) -> tuple[int, ...]:
    try:
        return tuple(int(v) for v in values)
    except Exception as exc:  # pragma: no cover - defensive
        raise TypeError(
            f"{name} must be a sequence of integers, received {values!r}"
        ) from exc


def _flatten_padding(pads: Sequence[Sequence[int]]) -> list[int]:
    befores: list[int] = []
    afters: list[int] = []
    for pair in pads:
        if len(pair) != 2:
            raise ValueError(f"Padding entry must have length 2, received {pair!r}")
        lo, hi = int(pair[0]), int(pair[1])
        befores.append(lo)
        afters.append(hi)
    return befores + afters


@register_native_primitive(
    jaxpr_primitive=lax.reduce_window_sum_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.reduce_window_sum.html",
    onnx=[
        {
            "component": "LpPool",
            "doc": "https://onnx.ai/onnx/operators/onnx__LpPool.html",
        },
        {
            "component": "Conv",
            "doc": "https://onnx.ai/onnx/operators/onnx__Conv.html",
        },
        {
            "component": "Gather",
            "doc": "https://onnx.ai/onnx/operators/onnx__Gather.html",
        },
        {
            "component": "CumSum",
            "doc": "https://onnx.ai/onnx/operators/onnx__CumSum.html",
        },
    ],
    since="0.10.1",
    context="primitives.lax",
    component="reduce_window_sum",
    testcases=[
        {
            "testcase": "reduce_window_sum_valid",
            "callable": lambda x: reduce_window_sum(
                x,
                window_dimensions=(3,),
                window_strides=(1,),
                padding=((0, 0),),
            ),
            "input_shapes": [(8,)],
            "post_check_onnx_graph": EG(
                ["Unsqueeze -> Unsqueeze -> Conv -> Squeeze"], no_unused_inputs=True
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "reduce_window_sum_same_padding",
            "callable": lambda x: reduce_window_sum(
                x,
                window_dimensions=(2, 2),
                window_strides=(1, 1),
                padding=((0, 1), (0, 1)),
            ),
            "input_shapes": [(3, 3)],
            "post_check_onnx_graph": EG(
                ["Unsqueeze -> Unsqueeze -> Conv -> Squeeze"], no_unused_inputs=True
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "reduce_window_sum_stride_dilate",
            "callable": lambda x: reduce_window_sum(
                x,
                window_dimensions=(1, 3),
                window_strides=(2, 1),
                padding=((0, 0), (1, 1)),
                window_dilation=(1, 2),
            ),
            "input_shapes": [(3, 5)],
            "post_check_onnx_graph": EG(
                ["Unsqueeze -> Unsqueeze -> Conv -> Squeeze"], no_unused_inputs=True
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "reduce_window_sum_int32",
            "callable": lambda x: reduce_window_sum(
                x,
                window_dimensions=(3,),
                window_strides=(1,),
                padding=((0, 0),),
            ),
            "input_values": [np.arange(8, dtype=np.int32)],
            "post_check_onnx_graph": EG(
                ["Gather -> CumSum -> Gather"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "reduce_window_sum_base_dilation",
            "callable": lambda x: reduce_window_sum(
                x,
                window_dimensions=(2,),
                window_strides=(1,),
                padding=((0, 0),),
                base_dilation=(2,),
            ),
            "input_shapes": [(4,)],
            "post_check_onnx_graph": EG(
                [
                    "Reshape -> Pad -> Reshape -> Slice -> Unsqueeze -> Unsqueeze -> Conv -> Squeeze"
                ],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "reduce_window_sum_abs_lppool_opset23",
            "callable": lambda x: reduce_window_sum(
                jax.numpy.abs(x),
                window_dimensions=(2, 2),
                window_strides=(1, 1),
                padding=((0, 1), (0, 1)),
            ),
            "input_shapes": [(3, 3)],
            "opset_version": 23,
            "post_check_onnx_graph": EG(
                ["Abs -> Unsqueeze -> Unsqueeze -> LpPool -> Squeeze"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
        {
            "testcase": "reduce_window_sum_abs_lppool_dilated_opset23",
            "callable": lambda x: reduce_window_sum(
                jax.numpy.abs(x),
                window_dimensions=(1, 3),
                window_strides=(2, 1),
                padding=((0, 0), (1, 1)),
                window_dilation=(1, 2),
            ),
            "input_shapes": [(3, 5)],
            "opset_version": 23,
            "post_check_onnx_graph": EG(
                ["Abs -> Unsqueeze -> Unsqueeze -> LpPool -> Squeeze"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
    ],
)
class ReduceWindowSumPlugin(PrimitiveLeafPlugin):
    """Lower floating sliding sums via Conv and integer sums via CumSum."""

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        operand_var = eqn.invars[0]
        out_var = eqn.outvars[0]
        params = getattr(eqn, "params", {})

        window_dims = _normalize_int_tuple(
            params.get("window_dimensions", ()), "window_dimensions"
        )
        if not window_dims:
            raise ValueError("reduce_window_sum requires non-empty window_dimensions")

        window_strides = _normalize_int_tuple(
            params.get("window_strides", (1,) * len(window_dims)), "window_strides"
        )
        padding_raw = params.get("padding", tuple((0, 0) for _ in window_dims))
        if isinstance(padding_raw, str):
            raise ValueError(
                "reduce_window_sum lowering expects concrete padding pairs inside JAX eqn"
            )
        padding_pairs = tuple(tuple(pair) for pair in padding_raw)
        if len(padding_pairs) != len(window_dims):
            raise ValueError(
                f"Padding rank mismatch: expected {len(window_dims)}, received {padding_pairs}"
            )

        base_dilation = _normalize_int_tuple(
            params.get("base_dilation", (1,) * len(window_dims)), "base_dilation"
        )
        window_dilation = _normalize_int_tuple(
            params.get("window_dilation", (1,) * len(window_dims)), "window_dilation"
        )

        dtype = operand_var.aval.dtype
        known = all(is_known(amount) for pair in padding_pairs for amount in pair)
        if (
            dtype == np.float64
            or jnp.issubdtype(dtype, np.complexfloating)
            or not (known or jnp.issubdtype(dtype, jnp.floating))
        ):
            # ONNX Runtime has no float64 Conv and no float64 LpPool.
            lower_decomposition(
                ctx,
                eqn,
                window_sum,
                window_dimensions=window_dims,
                window_strides=window_strides,
                padding=padding_pairs,
                base_dilation=base_dilation,
                window_dilation=window_dilation,
            )
            return

        operand_val = ctx.get_value_for_var(
            operand_var, name_hint=ctx.fresh_name("reduce_window_sum_in")
        )
        out_val = ctx.get_value_for_var(
            out_var, name_hint=ctx.fresh_name("reduce_window_sum_out")
        )

        aval_dtype = getattr(getattr(operand_var, "aval", None), "dtype", None)
        if aval_dtype is None:
            raise TypeError("reduce_window_sum operand dtype is unknown")
        np_dtype = np.dtype(aval_dtype)
        dtype_enum = numpy_dtype_to_ir(np_dtype)
        if dtype_enum is None:
            raise TypeError(f"Unsupported dtype for reduce_window_sum: {np_dtype}")

        conv_np_dtype = np_dtype
        conv_dtype_enum = dtype_enum

        operand_shape: tuple[DimInput, ...] = tuple(
            getattr(getattr(operand_var, "aval", None), "shape", ()) or ()
        )
        out_shape: tuple[DimInput, ...] = tuple(
            getattr(getattr(out_var, "aval", None), "shape", ()) or ()
        )
        if jnp.issubdtype(np_dtype, np.integer) or np_dtype == np.bool_:
            result = self._lower_integer_sum(
                ctx,
                operand_val,
                operand_shape,
                out_shape,
                np_dtype,
                dtype_enum,
                window_dims,
                window_strides,
                padding_pairs,
                base_dilation,
                window_dilation,
            )
            ctx.bind_value_for_var(out_var, result)
            return

        opset = int(getattr(ctx.builder, "opset", 21))
        operand_producer = None
        operand_producer_getter = getattr(operand_val, "producer", None)
        if callable(operand_producer_getter):
            operand_producer = operand_producer_getter()
        abs_input_pattern = getattr(operand_producer, "op_type", "") == "Abs"
        use_lppool = (
            opset >= 22
            and abs_input_pattern
            and jnp.issubdtype(np_dtype, np.floating)
            and all(int(v) == 1 for v in base_dilation)
        )

        working_val = operand_val

        dilated_val, dilated_shape = self._apply_base_dilation(
            ctx,
            working_val,
            operand_shape,
            base_dilation,
            conv_np_dtype,
            conv_dtype_enum,
        )
        operand_shape = dilated_shape
        working_val = dilated_val

        # Without a moving axis the window copies elements; slide over the last one.
        moving = moving_axes(window_dims, window_strides, padding_pairs) or (
            len(window_dims) - 1,
        )
        layout = WindowLayout(
            ctx, operand_shape, moving, name="reduce_window_sum", channels=False
        )
        lifted = layout.enter(working_val)
        window_dims = tuple(window_dims[a] for a in moving)
        window_strides = tuple(window_strides[a] for a in moving)
        window_dilation = tuple(window_dilation[a] for a in moving)
        padding_pairs = tuple(padding_pairs[a] for a in moving)

        kernel_shape = (1, 1) + tuple(window_dims)
        conv_kwargs: dict[str, object] = {
            "strides": window_strides,
            "group": 1,
        }
        lifted, pads = pad_spatial_axes(
            ctx,
            lifted,
            padding_pairs,
            sizes=layout.shape[2:],
            window=window_dims,
            strides=window_strides,
            dilations=window_dilation,
        )
        conv_kwargs.update(pads)
        if any(d != 1 for d in window_dilation):
            conv_kwargs["dilations"] = window_dilation

        if use_lppool:
            lppool_kwargs: dict[str, object] = {
                "kernel_shape": tuple(window_dims),
                "strides": window_strides,
                "p": 1,
                **pads,
            }
            if any(d != 1 for d in window_dilation):
                lppool_kwargs["dilations"] = window_dilation
            conv_out = cast(
                ir.Value,
                ctx.builder.LpPool(
                    lifted,
                    _outputs=[ctx.fresh_name("reduce_window_sum_lppool")],
                    **lppool_kwargs,
                ),
            )
        else:
            kernel_array = np.ones(kernel_shape, dtype=conv_np_dtype)
            kernel_val = ctx.builder.add_initializer_from_array(
                name=ctx.fresh_name("reduce_window_sum_kernel"),
                array=kernel_array,
            )
            kernel_val.type = ir.TensorType(conv_dtype_enum)
            _stamp_type_and_shape(kernel_val, kernel_shape)
            _ensure_value_metadata(ctx, kernel_val)
            conv_out = cast(
                ir.Value,
                ctx.builder.Conv(
                    lifted,
                    kernel_val,
                    _outputs=[ctx.fresh_name("reduce_window_sum_conv")],
                    **conv_kwargs,
                ),
            )
        conv_out.type = ir.TensorType(conv_dtype_enum)
        _stamp_type_and_shape(
            conv_out, (*layout.shape[:2], *(out_shape[a] for a in moving))
        )
        _ensure_value_metadata(ctx, conv_out)
        ctx.bind_value_for_var(out_var, layout.leave(conv_out, out_shape, out_val))

    def _lower_integer_sum(
        self,
        ctx: LoweringContextProtocol,
        operand: ir.Value,
        operand_shape: tuple[DimInput, ...],
        out_shape: tuple[DimInput, ...],
        np_dtype: np.dtype[Any],
        dtype_enum: ir.DataType,
        window_dims: tuple[int, ...],
        window_strides: tuple[int, ...],
        padding: tuple[tuple[int, ...], ...],
        base_dilation: tuple[int, ...],
        window_dilation: tuple[int, ...],
    ) -> ir.Value:
        # A window sum is separable across axes. Gather each axis's windows,
        # then sum that added window dimension using integer arithmetic.
        # This preserves fixed-width wraparound, unlike float Conv + Cast.
        # ORT 1.31.1 CPU ReduceSum saturates signed overflow; CumSum wraps.
        # CPU CumSum has signed integer kernels. Fixed-width integer Cast
        # reinterprets out-of-range bits, so unsigned work can use the matching
        # signed representation and cast back with identical modular results.
        work_dtype = np.dtype(np.int64 if np_dtype.itemsize == 8 else np.int32)
        work_enum = numpy_dtype_to_ir(work_dtype)
        value = operand
        if work_enum != dtype_enum:
            value = _builder_op(
                ctx,
                "Cast",
                [value],
                name_hint="rw_int_widen",
                dtype=work_enum,
                shape=operand_shape,
                attributes={"to": int(work_enum.value)},
            )
        value, shape = self._apply_base_dilation(
            ctx, value, operand_shape, base_dilation, work_dtype, work_enum
        )
        pads = _flatten_padding(padding)
        if any(pads):
            zero = ctx.builder.add_initializer_from_array(
                name=ctx.fresh_name("rw_int_zero"),
                array=np.asarray(0, dtype=work_dtype),
            )
            shape = tuple(
                int(cast(int, dim)) + lo + hi if _is_static_int(dim) else None
                for dim, (lo, hi) in zip(shape, padding)
            )
            value = _builder_op(
                ctx,
                "Pad",
                [value, _const_i64(ctx, pads, "rw_int_pads"), zero],
                name_hint="rw_int_pad",
                dtype=work_enum,
                shape=shape,
                attributes={"mode": "constant"},
            )

        zero_i64 = _const_i64(ctx, 0, "rw_int_start")
        for axis, (window, stride, dilation) in enumerate(
            zip(window_dims, window_strides, window_dilation)
        ):
            if window == stride == 1:
                continue
            extent = _gather_int_scalar(
                ctx, _shape_of(ctx, value, "rw_int_shape"), axis, "rw_int_extent"
            )
            effective_window = (window - 1) * dilation + 1
            # Range(0, extent - effective_window + 1, stride) gives every
            # legal start, including symbolic input lengths at runtime.
            limit = _builder_op(
                ctx,
                "Sub",
                [extent, _const_i64(ctx, effective_window - 1, "rw_int_span")],
                name_hint="rw_int_limit",
                dtype=ir.DataType.INT64,
                shape=(),
            )
            starts = _builder_op(
                ctx,
                "Range",
                [zero_i64, limit, _const_i64(ctx, stride, "rw_int_stride")],
                name_hint="rw_int_starts",
                dtype=ir.DataType.INT64,
                shape=(out_shape[axis],),
            )
            starts = _builder_op(
                ctx,
                "Unsqueeze",
                [starts, _const_i64(ctx, [1], "rw_int_column")],
                name_hint="rw_int_starts_column",
                dtype=ir.DataType.INT64,
                shape=(out_shape[axis], 1),
            )
            offsets = _const_i64(
                ctx, np.arange(window, dtype=np.int64) * dilation, "rw_int_offsets"
            )
            indices = _builder_op(
                ctx,
                "Add",
                [starts, offsets],
                name_hint="rw_int_indices",
                dtype=ir.DataType.INT64,
                shape=(out_shape[axis], window),
            )
            gathered_shape = (
                shape[:axis] + (out_shape[axis], window) + shape[axis + 1 :]
            )
            value = _builder_op(
                ctx,
                "Gather",
                [value, indices],
                name_hint="rw_int_windows",
                dtype=work_enum,
                shape=gathered_shape,
                attributes={"axis": axis},
            )
            shape = shape[:axis] + (out_shape[axis],) + shape[axis + 1 :]
            value = _builder_op(
                ctx,
                "CumSum",
                [value, _const_i64(ctx, axis + 1, "rw_int_sum_axis")],
                name_hint="rw_int_prefix_sum",
                dtype=work_enum,
                shape=gathered_shape,
            )
            value = _builder_op(
                ctx,
                "Gather",
                [value, _const_i64(ctx, -1, "rw_int_last")],
                name_hint="rw_int_sum",
                dtype=work_enum,
                shape=shape,
                attributes={"axis": axis + 1},
            )
        if work_enum != dtype_enum:
            value = _builder_op(
                ctx,
                "Cast",
                [value],
                name_hint="rw_int_narrow",
                dtype=dtype_enum,
                shape=out_shape,
                attributes={"to": int(dtype_enum.value)},
            )
        return value

    def _apply_base_dilation(
        self,
        ctx: LoweringContextProtocol,
        tensor: ir.Value,
        operand_shape: Sequence[DimInput],
        base_dilation: tuple[int, ...],
        conv_np_dtype: np.dtype[Any],
        conv_dtype_enum: ir.DataType,
    ) -> tuple[ir.Value, tuple[DimInput, ...]]:
        if all(int(b) == 1 for b in base_dilation):
            return tensor, tuple(
                int(dim) if isinstance(dim, (int, np.integer)) else dim
                for dim in operand_shape
            )

        if any(not _is_static_int(dim) for dim in operand_shape):
            raise NotImplementedError(
                "reduce_window_sum base_dilation currently requires static operand shape"
            )

        static_operand_shape = tuple(cast(int, dim) for dim in operand_shape)
        shape_list = [int(dim) for dim in static_operand_shape]
        original_dims = [int(dim) for dim in static_operand_shape]
        builder = ctx.builder
        work_val = tensor

        zero_scalar = builder.add_initializer_from_array(
            name=ctx.fresh_name("reduce_window_sum_zero"),
            array=np.asarray(0, dtype=conv_np_dtype),
        )
        zero_scalar.type = ir.TensorType(conv_dtype_enum)
        _stamp_type_and_shape(zero_scalar, ())
        _ensure_value_metadata(ctx, zero_scalar)

        for axis, dilation in enumerate(base_dilation):
            dilation = int(dilation)
            if dilation == 1:
                continue

            dim_value = original_dims[axis]
            if dim_value == 0:
                continue

            reshape_dims = shape_list[:axis] + [dim_value, 1] + shape_list[axis + 1 :]
            reshape_shape_val = builder.add_initializer_from_array(
                name=ctx.fresh_name("reduce_window_sum_base_shape"),
                array=np.asarray(reshape_dims, dtype=np.int64),
            )
            reshape_shape_val.type = ir.TensorType(ir.DataType.INT64)
            _stamp_type_and_shape(reshape_shape_val, (len(reshape_dims),))
            _ensure_value_metadata(ctx, reshape_shape_val)

            reshaped = cast(
                ir.Value,
                builder.Reshape(
                    work_val,
                    reshape_shape_val,
                    _outputs=[ctx.fresh_name("reduce_window_sum_base_reshape1")],
                ),
            )
            reshaped.type = ir.TensorType(conv_dtype_enum)
            _stamp_type_and_shape(reshaped, tuple(reshape_dims))
            _ensure_value_metadata(ctx, reshaped)
            work_val = reshaped
            shape_list = list(reshape_dims)

            pads = [0] * (2 * len(shape_list))
            pads[axis + 1 + len(shape_list)] = dilation - 1
            pads_val = builder.add_initializer_from_array(
                name=ctx.fresh_name("reduce_window_sum_base_pads"),
                array=np.asarray(pads, dtype=np.int64),
            )
            pads_val.type = ir.TensorType(ir.DataType.INT64)
            _stamp_type_and_shape(pads_val, (len(pads),))
            _ensure_value_metadata(ctx, pads_val)

            padded = cast(
                ir.Value,
                builder.Pad(
                    work_val,
                    pads_val,
                    zero_scalar,
                    mode="constant",
                    _outputs=[ctx.fresh_name("reduce_window_sum_base_pad")],
                ),
            )
            padded.type = ir.TensorType(conv_dtype_enum)
            padded_dims = list(shape_list)
            padded_dims[axis + 1] = 1 + (dilation - 1)
            _stamp_type_and_shape(padded, tuple(padded_dims))
            _ensure_value_metadata(ctx, padded)
            work_val = padded
            shape_list = padded_dims

            collapsed_dims = (
                shape_list[:axis] + [dim_value * dilation] + shape_list[axis + 2 :]
            )
            collapse_shape_val = builder.add_initializer_from_array(
                name=ctx.fresh_name("reduce_window_sum_base_shape2"),
                array=np.asarray(collapsed_dims, dtype=np.int64),
            )
            collapse_shape_val.type = ir.TensorType(ir.DataType.INT64)
            _stamp_type_and_shape(collapse_shape_val, (len(collapsed_dims),))
            _ensure_value_metadata(ctx, collapse_shape_val)

            collapsed = cast(
                ir.Value,
                builder.Reshape(
                    work_val,
                    collapse_shape_val,
                    _outputs=[ctx.fresh_name("reduce_window_sum_base_reshape2")],
                ),
            )
            collapsed.type = ir.TensorType(conv_dtype_enum)
            _stamp_type_and_shape(collapsed, tuple(collapsed_dims))
            _ensure_value_metadata(ctx, collapsed)
            work_val = collapsed
            shape_list = list(collapsed_dims)

            desired = (dim_value - 1) * dilation + 1
            total = dim_value * dilation
            if desired < total:
                starts_val = builder.add_initializer_from_array(
                    name=ctx.fresh_name("reduce_window_sum_base_starts"),
                    array=np.zeros((1,), dtype=np.int64),
                )
                ends_val = builder.add_initializer_from_array(
                    name=ctx.fresh_name("reduce_window_sum_base_ends"),
                    array=np.asarray([desired], dtype=np.int64),
                )
                axes_val = builder.add_initializer_from_array(
                    name=ctx.fresh_name("reduce_window_sum_base_axes"),
                    array=np.asarray([axis], dtype=np.int64),
                )
                steps_val = builder.add_initializer_from_array(
                    name=ctx.fresh_name("reduce_window_sum_base_steps"),
                    array=np.asarray([1], dtype=np.int64),
                )
                for val in (starts_val, ends_val, axes_val, steps_val):
                    val.type = ir.TensorType(ir.DataType.INT64)
                    _stamp_type_and_shape(val, (1,))
                    _ensure_value_metadata(ctx, val)

                sliced = cast(
                    ir.Value,
                    builder.Slice(
                        work_val,
                        starts_val,
                        ends_val,
                        axes_val,
                        steps_val,
                        _outputs=[ctx.fresh_name("reduce_window_sum_base_slice")],
                    ),
                )
                sliced.type = ir.TensorType(conv_dtype_enum)
                new_dims = list(shape_list)
                new_dims[axis] = desired
                _stamp_type_and_shape(sliced, tuple(new_dims))
                _ensure_value_metadata(ctx, sliced)
                work_val = sliced
                shape_list = new_dims
            else:
                shape_list[axis] = total

        return work_val, tuple(int(d) for d in shape_list)
