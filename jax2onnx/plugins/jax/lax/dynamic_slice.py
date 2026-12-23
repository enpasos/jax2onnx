# jax2onnx/plugins/jax/lax/dynamic_slice.py

from typing import Any, Dict, cast

import jax
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import Literal
from jax2onnx.converter.typing_support import (
    LoweringContextProtocol,
    SymbolicDimOrigin,
)
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins._ir_shapes import _ensure_value_metadata, _stamp_type_and_shape
from jax2onnx.plugins._axis0_utils import _axis0_debug
from jax2onnx.plugins._loop_extent_meta import (
    get_axis0_override,
    propagate_axis0_override,
    set_axis0_override,
)
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)
from jax2onnx.plugins.jax.lax._index_utils import (
    _const_i64,
    _cast_to_i64,
    _infer_rank,
)


def _static_start(ctx: LoweringContextProtocol, start_var: Any) -> int | None:
    """Return a start index that is known while exporting."""
    if isinstance(start_var, Literal):
        return int(start_var.val)
    value = ctx.lookup_value_for_var(start_var)
    constant = None if value is None else ir.convenience.get_const_tensor(value)
    if constant is None or constant.size != 1:
        return None
    return int(constant.numpy().item())


@register_native_primitive(
    jaxpr_primitive=jax.lax.dynamic_slice_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.dynamic_slice.html",
    onnx=[
        {
            "component": "Slice",
            "doc": "https://onnx.ai/onnx/operators/onnx__Slice.html",
        }
    ],
    since="0.1.0",
    context="primitives.lax",
    component="dynamic_slice",
    testcases=[
        {
            "testcase": "dynamic_slice_test1",
            "callable": lambda x: jax.lax.dynamic_slice(x, [1], [2]),
            "input_shapes": [(5,)],
            "post_check_onnx_graph": EG(
                [
                    {
                        "path": "Slice:2",
                        "inputs": {3: {"const": 0.0}},
                    }
                ],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "dynamic_slice_start_clamped",
            "callable": lambda x, i: jax.lax.dynamic_slice(x, (i, i // 9), (2, 3)),
            "input_values": [
                np.arange(24, dtype=np.float32).reshape(4, 6),
                np.asarray(9, dtype=np.int32),
            ],
            "expected_output_shapes": [(2, 3)],
            "post_check_onnx_graph": EG(
                ["Concat:2 -> Max:2 -> Min:2 -> Slice:2x3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "dynamic_slice_2d",
            "callable": lambda x: jax.lax.dynamic_slice(x, (1, 2), (2, 3)),
            "input_shapes": [(4, 6)],
            "post_check_onnx_graph": EG(
                ["Slice:2x3"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "dynamic_slice_3d",
            "callable": lambda x: jax.lax.dynamic_slice(x, (1, 0, 2), (2, 3, 1)),
            "input_shapes": [(3, 4, 5)],
            "post_check_onnx_graph": EG(
                ["Slice:2x3x1"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "dynamic_slice_vit_like",
            "context": "jax.lax.dynamic_slice",
            "callable": lambda x: jax.lax.dynamic_slice(
                x, (0, 0, 0), (x.shape[0], 1, 256)
            ),
            "input_shapes": [("B", 50, 256)],
            "expected_output_shapes": [("B", 1, 256)],
            "post_check_onnx_graph": EG(
                ["Slice:Bx1x256"],
                symbols={"B": None},
                no_unused_inputs=True,
            ),
        },
    ],
)
class DynamicSlicePlugin(PrimitiveLeafPlugin):
    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        operand_var = eqn.invars[0]
        start_vars = eqn.invars[1:]
        out_var = eqn.outvars[0]

        operand_val = ctx.get_value_for_var(
            operand_var, name_hint=ctx.fresh_name("dyn_slice_in")
        )
        out_spec = ctx.get_value_for_var(
            out_var, name_hint=ctx.fresh_name("dyn_slice_out")
        )

        origin_getter = getattr(ctx, "get_symbolic_dim_origin", None)
        shape_cache: Dict[ir.Value, ir.Value] = {}

        def _shape_vec_for(src: ir.Value, axis: int) -> ir.Value:
            shape_val = shape_cache.get(src)
            if shape_val is not None:
                return shape_val
            rank = _infer_rank(src, axis)
            shape_val = cast(
                ir.Value,
                ctx.builder.Shape(src, _outputs=[ctx.fresh_name("dyn_slice_shape")]),
            )
            shape_val.type = ir.TensorType(ir.DataType.INT64)
            _stamp_type_and_shape(shape_val, (rank,))
            _ensure_value_metadata(ctx, shape_val)
            shape_cache[src] = shape_val
            return shape_val

        def _symbolic_dim_vector(dim_expr: Any, idx: int) -> ir.Value:
            if origin_getter is None:
                raise ValueError(
                    f"Symbolic dimension '{dim_expr}' encountered without origin resolver"
                )
            origin = SymbolicDimOrigin.resolve(origin_getter, dim_expr)
            if origin is None:
                raise ValueError(
                    f"Symbolic dimension '{dim_expr}' has no registered origin"
                )
            axis = int(origin.axis)
            shape_vec = _shape_vec_for(origin.value, axis)
            gather_idx = _const_i64(ctx, [axis], f"dyn_slice_size_axis_{idx}")
            gathered: ir.Value = ctx.builder.Gather(
                shape_vec,
                gather_idx,
                axis=0,
                _outputs=[ctx.fresh_name("dyn_slice_size")],
            )
            gathered.type = ir.TensorType(ir.DataType.INT64)
            return gathered

        rank = len(getattr(operand_var.aval, "shape", ()))
        if rank != len(start_vars):
            raise ValueError(
                f"dynamic_slice expected {rank} start indices but got {len(start_vars)}"
            )

        slice_sizes = eqn.params.get("slice_sizes", ())
        try:
            const_sizes = [int(v) for v in slice_sizes]
            slice_sizes_val = _const_i64(ctx, const_sizes, "dyn_slice_sizes")
        except Exception:
            size_vectors = []
            all_const = True
            for idx, val in enumerate(slice_sizes):
                try:
                    const_val = int(val)
                except Exception:
                    const_val = None
                if const_val is not None:
                    size_vectors.append(
                        _const_i64(ctx, [const_val], f"dyn_slice_size_const_{idx}")
                    )
                else:
                    all_const = False
                    size_vectors.append(_symbolic_dim_vector(val, idx))
            if all_const:
                slice_sizes_val = _const_i64(
                    ctx,
                    [int(v) for v in slice_sizes],
                    "dyn_slice_sizes",
                )
            else:
                if len(size_vectors) == 1 and len(slice_sizes) == 1:
                    slice_sizes_val = size_vectors[0]
                else:
                    slice_sizes_val = ctx.builder.Concat(
                        *size_vectors,
                        axis=0,
                        _outputs=[ctx.fresh_name("dyn_slice_sizes")],
                    )
                    slice_sizes_val.type = ir.TensorType(ir.DataType.INT64)
                    _stamp_type_and_shape(slice_sizes_val, (len(slice_sizes),))
                    _ensure_value_metadata(ctx, slice_sizes_val)

        # JAX moves a start index so that the slice stays inside the operand.
        operand_dims = tuple(operand_var.aval.shape)
        full_axes = [
            dim is size or dim == size for dim, size in zip(operand_dims, slice_sizes)
        ]
        limits = [
            (
                int(dim) - int(size)
                if isinstance(dim, (int, np.integer))
                and isinstance(size, (int, np.integer))
                else None
            )
            for dim, size in zip(operand_dims, slice_sizes)
        ]
        const_starts: list[int | None] = []
        for start_var, full, limit in zip(start_vars, full_axes, limits):
            start = 0 if full else _static_start(ctx, start_var)
            if start is not None and limit is not None:
                start = min(max(start, 0), limit)
            elif start is not None and start > 0:
                start = None  # The valid range is known only at run time.
            const_starts.append(None if start is None else max(start, 0))

        if all(start is not None for start in const_starts):
            starts_concat = _const_i64(ctx, const_starts, "dyn_slice_starts")
        else:
            starts_vec_parts = []
            axes_const = _const_i64(ctx, [0], "dyn_slice_unsq_axis")
            for start_var, start in zip(start_vars, const_starts):
                if start is not None:
                    starts_vec_parts.append(
                        _const_i64(ctx, [start], "dyn_slice_start_const")
                    )
                    continue
                start_val = ctx.get_value_for_var(
                    start_var, name_hint=ctx.fresh_name("dyn_slice_start")
                )
                unsqueezed = ctx.builder.Unsqueeze(
                    _cast_to_i64(ctx, start_val, "dyn_slice_start_i64"),
                    axes_const,
                    _outputs=[ctx.fresh_name("dyn_slice_unsq")],
                )
                unsqueezed.type = ir.TensorType(ir.DataType.INT64)
                _stamp_type_and_shape(unsqueezed, (1,))
                _ensure_value_metadata(ctx, unsqueezed)
                starts_vec_parts.append(unsqueezed)

            def _vector(op_type: str, *inputs: ir.Value, **attributes: Any) -> ir.Value:
                value: ir.Value = getattr(ctx.builder, op_type)(
                    *inputs,
                    _outputs=[ctx.fresh_name(f"dyn_slice_{op_type.lower()}")],
                    **attributes,
                )
                value.type = ir.TensorType(ir.DataType.INT64)
                _stamp_type_and_shape(value, (rank,))
                _ensure_value_metadata(ctx, value)
                return value

            requested = _vector("Concat", *starts_vec_parts, axis=0)
            upper = (
                _const_i64(ctx, limits, "dyn_slice_limits")
                if all(limit is not None for limit in limits)
                else _vector(
                    "Sub", _shape_vec_for(operand_val, rank - 1), slice_sizes_val
                )
            )
            lower = _const_i64(ctx, [0] * rank, "dyn_slice_zeros")
            starts_concat = _vector("Min", _vector("Max", requested, lower), upper)

        ends_val = ctx.builder.Add(
            starts_concat,
            slice_sizes_val,
            _outputs=[ctx.fresh_name("dyn_slice_ends")],
        )
        ends_val.type = ir.TensorType(ir.DataType.INT64)
        _stamp_type_and_shape(ends_val, (rank,))
        _ensure_value_metadata(ctx, ends_val)

        axes_val = _const_i64(ctx, list(range(rank)), "dyn_slice_axes")

        inputs = [operand_val, starts_concat, ends_val, axes_val]
        strides = eqn.params.get("strides")
        if strides:
            inputs.append(_const_i64(ctx, strides, "dyn_slice_strides"))

        desired_name = getattr(out_spec, "name", None) or ctx.fresh_name("Slice")
        producer = getattr(out_spec, "producer", lambda: None)
        if callable(producer) and producer() is not None:
            desired_name = ctx.fresh_name("Slice")

        result = ctx.builder.Slice(
            *inputs,
            _outputs=[desired_name],
        )

        output_shape = tuple(getattr(out_var.aval, "shape", ()))
        _stamp_type_and_shape(result, output_shape)
        result_dtype = getattr(getattr(operand_val, "type", None), "dtype", None)
        if result_dtype is None:
            result_dtype = getattr(getattr(out_spec, "type", None), "dtype", None)
        if result_dtype is not None:
            result.type = ir.TensorType(result_dtype)
        _ensure_value_metadata(ctx, result)

        x_override = get_axis0_override(operand_val)
        spec_override = get_axis0_override(out_spec)
        axis0_extent = None
        if output_shape:
            dim0 = output_shape[0]
            if isinstance(dim0, (int, np.integer)):
                axis0_extent = int(dim0)
        override_sources = (x_override, spec_override)
        _axis0_debug(
            "dynamic_slice override sources "
            f"value={getattr(result, 'name', None)} "
            f"sources={override_sources} "
            f"x={getattr(operand_val, 'name', None)} "
            f"spec={getattr(out_spec, 'name', None)}"
        )

        def _compatible_override(candidate: object) -> bool:
            if not isinstance(candidate, (int, np.integer)):
                return False
            cand_int = int(candidate)
            if cand_int <= 1:
                return False
            if axis0_extent is None:
                return True
            return axis0_extent > 1 and cand_int == axis0_extent

        override_candidates: list[int] = []
        for candidate in override_sources:
            if _compatible_override(candidate) and isinstance(
                candidate, (int, np.integer)
            ):
                override_candidates.append(int(candidate))
        _axis0_debug(
            "dynamic_slice override candidates "
            f"value={getattr(result, 'name', None)} "
            f"candidates={override_candidates}"
        )
        axis0_override = max(override_candidates, default=None)
        if (
            axis0_override is None
            and isinstance(axis0_extent, int)
            and axis0_extent > 1
        ):
            axis0_override = axis0_extent
        if axis0_override is None and axis0_extent is None:
            propagate_axis0_override(operand_val, result)
        if axis0_override is not None:
            set_axis0_override(result, axis0_override)
        ctx.bind_value_for_var(out_var, result)
