# jax2onnx/plugins/jax/lax/dynamic_update_slice.py

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import onnx_ir as ir

from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._ir_shapes import _stamp_type_and_shape
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.jax.core._decomposition import lower_decomposition
from jax2onnx.plugins.jax.lax._index_utils import _cast_to_i64, _const_i64
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)


def _update_slice(
    operand: jax.Array, update: jax.Array, *starts: jax.Array
) -> jax.Array:
    axes = [
        axis
        for axis, (size, total) in enumerate(zip(update.shape, operand.shape))
        if size != total
    ]
    if not axes:
        return update
    return jax.lax.scatter(
        operand,
        jnp.stack([starts[axis] for axis in axes]),
        update,
        jax.lax.ScatterDimensionNumbers(tuple(range(update.ndim)), (), tuple(axes)),
        mode=jax.lax.GatherScatterMode.CLIP,
    )


def _cache_axis(ctx: LoweringContextProtocol, eqn: Any) -> int | None:
    """The axis of an update that ``TensorScatter`` can write, for each batch entry."""
    operand, update, *starts = eqn.invars
    sizes = list(zip(update.aval.shape, operand.aval.shape, strict=True))
    axes = [axis for axis, (size, total) in enumerate(sizes) if size != total]
    if ctx.opset < 24 or len(axes) != 1 or axes == [0]:
        return None
    if not all(isinstance(size, int) for size in sizes[axes[0]]):
        return None
    if ctx.try_evaluate_const(starts[axes[0]]) is not None:
        return None
    return axes[0]


@register_native_primitive(
    jaxpr_primitive=jax.lax.dynamic_update_slice_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.dynamic_update_slice.html",
    onnx=[
        {
            "component": "TensorScatter",
            "doc": "https://onnx.ai/onnx/operators/onnx__TensorScatter.html",
        },
        {
            "component": "ScatterND",
            "doc": "https://onnx.ai/onnx/operators/onnx__ScatterND.html",
        },
    ],
    since="0.8.1",
    context="primitives.lax",
    component="dynamic_update_slice",
    testcases=[
        {
            "testcase": "dus_1d_scalar_update",
            "callable": lambda ref, val, idx: jax.lax.dynamic_update_slice(
                ref, val, (idx,)
            ),
            "input_shapes": [(10,), (1,), ()],
            "input_dtypes": [np.float32, np.float32, np.int32],
            "expected_output_shapes": [(10,)],
            "post_check_onnx_graph": EG(
                ["ScatterND:10"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "dus_1d_block_update",
            "callable": lambda ref, upd, idx: jax.lax.dynamic_update_slice(
                ref, upd, (idx,)
            ),
            "input_shapes": [(10,), (3,), ()],
            "input_dtypes": [np.float32, np.float32, np.int32],
            "expected_output_shapes": [(10,)],
            "post_check_onnx_graph": EG(
                ["ScatterND:10"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "dus_2d_block_update",
            "callable": lambda ref, upd, i, j: jax.lax.dynamic_update_slice(
                ref, upd, (i, j)
            ),
            "input_shapes": [(4, 4), (2, 2), (), ()],
            "input_dtypes": [np.float32, np.float32, np.int32, np.int32],
            "expected_output_shapes": [(4, 4)],
            "post_check_onnx_graph": EG(
                ["ScatterND:4x4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "dus_3d_block_update",
            "callable": lambda ref, upd, i, j, k: jax.lax.dynamic_update_slice(
                ref, upd, (i, j, k)
            ),
            "input_shapes": [(3, 4, 4), (1, 2, 2), (), (), ()],
            "input_dtypes": [np.float32, np.float32, np.int32, np.int32, np.int32],
            "expected_output_shapes": [(3, 4, 4)],
            "post_check_onnx_graph": EG(
                ["ScatterND:3x4x4"],
                no_unused_inputs=True,
            ),
        },
        {
            "testcase": "dus_4d_block_update",
            "callable": lambda ref, upd, a, b, c, d: jax.lax.dynamic_update_slice(
                ref, upd, (a, b, c, d)
            ),
            "input_shapes": [(5, 10, 10, 1), (1, 5, 5, 1), (), (), (), ()],
            "input_dtypes": [
                np.float32,
                np.float32,
                np.int32,
                np.int32,
                np.int32,
                np.int32,
            ],
            "expected_output_shapes": [(5, 10, 10, 1)],
            # The update covers the last axis, so its start does not matter.
            "post_check_onnx_graph": EG(
                ["Clip:1 -> Concat:3 -> Reshape -> Add -> ScatterND:5x10x10x1"]
            ),
        },
        {
            "testcase": "dus_tensorscatter_axis1_opset24",
            "callable": lambda ref, upd, idx: jax.lax.dynamic_update_slice(
                ref, upd, (0, idx, 0)
            ),
            "input_shapes": [(2, 5, 3), (2, 2, 3), ()],
            "input_dtypes": [np.float32, np.float32, np.int32],
            "expected_output_shapes": [(2, 5, 3)],
            "opset_version": 24,
            "post_check_onnx_graph": EG(
                ["Clip -> Expand:2 -> TensorScatter:2x5x3"],
                no_unused_inputs=True,
            ),
            "run_only_f32_variant": True,
        },
    ],
)
class DynamicUpdateSlicePlugin(PrimitiveLeafPlugin):
    """Lower ``lax.dynamic_update_slice`` as an update of one window."""

    def lower(self, ctx: LoweringContextProtocol, eqn: Any) -> None:
        axis = _cache_axis(ctx, eqn)
        if axis is None:
            lower_decomposition(ctx, eqn, _update_slice)
            return
        operand, update, *starts = eqn.invars
        limit = operand.aval.shape[axis] - update.aval.shape[axis]
        data = ctx.require_value_for_var(operand)

        def vector(name: str, shape: tuple[Any, ...]) -> ir.Value:
            value = ir.Value(
                name=ctx.fresh_name(name), type=ir.TensorType(ir.DataType.INT64)
            )
            _stamp_type_and_shape(value, shape)
            return value

        start = ctx.builder.op(
            "Clip",
            [
                _cast_to_i64(ctx, ctx.require_value_for_var(starts[axis]), "start"),
                _const_i64(ctx, 0, "first_start"),
                _const_i64(ctx, limit, "last_start"),
            ],
            output=vector("start", ()),
        )
        batch = operand.aval.shape[:1]
        batch_shape = (
            _const_i64(ctx, batch, "batch_shape")
            if isinstance(batch[0], int)
            else ctx.builder.op(
                "Shape",
                [data],
                {"start": 0, "end": 1},
                output=vector("batch_shape", (1,)),
            )
        )
        positions = ctx.builder.op(
            "Expand", [start, batch_shape], output=vector("write_positions", batch)
        )
        result = ir.Value(name=ctx.fresh_name("updated"), type=data.type)
        _stamp_type_and_shape(result, eqn.outvars[0].aval.shape)
        ctx.builder.op(
            "TensorScatter",
            [data, ctx.require_value_for_var(update), positions],
            {"axis": axis, "mode": "linear"},
            output=result,
        )
        ctx.bind_value_for_var(eqn.outvars[0], result)
