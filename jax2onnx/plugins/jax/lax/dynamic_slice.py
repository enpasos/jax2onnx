# jax2onnx/plugins/jax/lax/dynamic_slice.py

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import numpy as np
import onnx_ir as ir

from jax2onnx._compat.jax import JaxprEqn
from jax2onnx.converter.typing_support import LoweringContextProtocol
from jax2onnx.plugins._post_check_onnx_graph import expect_graph as EG
from jax2onnx.plugins.plugin_system import (
    PrimitiveLeafPlugin,
    register_native_primitive,
)
from jax2onnx.plugins.jax.lax._index_utils import (
    _builder_op,
    _cast_to_i64,
    _const_i64,
    _lower_i64_vector,
)
from jax2onnx.plugins.jax.lax._positions import nearest_positions
from jax2onnx.plugins.jax.lax._slice_bounds import (
    cut_at_window,
    emit_slice,
    is_at_most,
)


def _read_positions(
    ctx: LoweringContextProtocol,
    x: ir.Value,
    shape: tuple[Any, ...],
    start_vars: Sequence[Any],
    known: Sequence[Any],
    sizes: tuple[Any, ...],
) -> ir.Value:
    """Read one position on every axis where the start is unknown.

    Each of these axes takes one ``Gather``. Only then, the other axes are sliced.
    """
    read = [
        axis
        for axis, (total, size) in enumerate(zip(shape, sizes, strict=True))
        if total != size and size == 1 and isinstance(known[axis], (int, type(None)))
    ]
    remaining = list(range(len(shape)))
    for axis in read:
        if known[axis] is None:
            position = ctx.require_value_for_var(start_vars[axis])
            if position.dtype not in (ir.DataType.INT32, ir.DataType.INT64):
                position = _cast_to_i64(ctx, position, "dyn_slice_start_i64")
            position = nearest_positions(ctx, position, [shape[axis]])
        else:
            position = ctx.builder.add_initializer_from_scalar(
                name=ctx.fresh_name("position"), value=np.int64(known[axis])
            )
        place = remaining.index(axis)
        remaining.remove(axis)
        x = _builder_op(
            ctx,
            "Gather",
            [x, position],
            name_hint="dyn_slice_read",
            dtype=x.dtype,
            shape=[shape[index] for index in remaining],
            attributes={"axis": place},
        )
    starts = [known[axis] for axis in remaining]
    lengths = [sizes[axis] for axis in remaining]
    totals = [shape[axis] for axis in remaining]
    if lengths != totals:
        ends = [start + length for start, length in zip(starts, lengths, strict=True)]
        x = emit_slice(ctx, x, totals, starts, ends, result_shape=lengths)
    return _builder_op(
        ctx,
        "Unsqueeze",
        [x, _const_i64(ctx, read, "dyn_slice_read_axes")],
        name_hint="dyn_slice_out",
        dtype=x.dtype,
        shape=sizes,
    )


def _cut_at_known_starts(
    ctx: LoweringContextProtocol,
    x: ir.Value,
    shape: tuple[Any, ...],
    start_vars: Sequence[Any],
    sizes: tuple[Any, ...],
) -> tuple[ir.Value, tuple[Any, ...], list[Any]]:
    """Cut ``x`` so that a window with a known start is inside of it for every size.

    The result is the part of ``x``, its shape, and the starts of the window in it. A
    start is None if the graph has to calculate it.
    """
    starts: list[Any] = [0] * len(shape)
    firsts, ends = [0] * len(shape), list(shape)
    for axis, (total, size) in enumerate(zip(shape, sizes, strict=True)):
        if total == size:
            continue
        (start,) = ctx.known_integers(start_vars[axis]) or (None,)
        limit = total - size
        if isinstance(start, int) and isinstance(limit, int):
            start = min(max(start, 0), limit)
        elif start is not None and not (
            is_at_most(0, start) and is_at_most(start, limit)
        ):
            cut = cut_at_window(start, size, total)
            start = None
            if cut is not None:
                firsts[axis], ends[axis], start = cut
        starts[axis] = start
    lengths = tuple(end - first for first, end in zip(firsts, ends, strict=True))
    x = emit_slice(ctx, x, shape, firsts, ends, result_shape=lengths)
    return x, lengths, starts


def _emit_dynamic_slice(
    ctx: LoweringContextProtocol,
    x: ir.Value,
    shape: tuple[Any, ...],
    start_vars: Sequence[Any],
    sizes: tuple[Any, ...],
) -> ir.Value:
    """Slice ``x`` at start indices that JAX moves so that the slice stays inside."""
    x, shape, known = _cut_at_known_starts(ctx, x, shape, start_vars, sizes)
    axes = [axis for axis, size in enumerate(sizes) if shape[axis] != size]
    if all(start is not None for start in known):
        ends = [start + size for start, size in zip(known, sizes, strict=True)]
        return emit_slice(ctx, x, shape, known, ends, result_shape=sizes)
    if all(sizes[axis] == 1 for axis in axes if known[axis] is None):
        return _read_positions(ctx, x, shape, start_vars, known, sizes)

    def vector(op_type: str, *inputs: ir.Value, **attributes: Any) -> ir.Value:
        return _builder_op(
            ctx,
            op_type,
            inputs,
            name_hint=f"dyn_slice_{op_type.lower()}",
            dtype=ir.DataType.INT64,
            shape=(len(axes),),
            attributes=attributes,
        )

    parts = []
    for axis in axes:
        if known[axis] is not None:
            part = _lower_i64_vector(ctx, [known[axis]], "dyn_slice_start")
        else:
            part = _builder_op(
                ctx,
                "Unsqueeze",
                [
                    _cast_to_i64(
                        ctx,
                        ctx.require_value_for_var(start_vars[axis]),
                        "dyn_slice_start_i64",
                    ),
                    _const_i64(ctx, [0], "dyn_slice_unsq_axis"),
                ],
                name_hint="dyn_slice_unsq",
                dtype=ir.DataType.INT64,
                shape=(1,),
            )
        parts.append(part)
    requested = parts[0] if len(parts) == 1 else vector("Concat", *parts, axis=0)
    limits = _lower_i64_vector(
        ctx, [shape[axis] - sizes[axis] for axis in axes], "dyn_slice_limits"
    )
    zeros = _const_i64(ctx, [0] * len(axes), "dyn_slice_zeros")
    starts = vector("Min", vector("Max", requested, zeros), limits)
    lengths = _lower_i64_vector(ctx, [sizes[axis] for axis in axes], "dyn_slice_sizes")
    return _builder_op(
        ctx,
        "Slice",
        [
            x,
            starts,
            vector("Add", starts, lengths),
            _const_i64(ctx, axes, "dyn_slice_axes"),
        ],
        name_hint="dyn_slice_out",
        dtype=x.dtype,
        shape=sizes,
    )


@register_native_primitive(
    jaxpr_primitive=jax.lax.dynamic_slice_p.name,
    jax_doc="https://docs.jax.dev/en/latest/_autosummary/jax.lax.dynamic_slice.html",
    onnx=[
        {
            "component": "Slice",
            "doc": "https://onnx.ai/onnx/operators/onnx__Slice.html",
        },
        {
            "component": "Gather",
            "doc": "https://onnx.ai/onnx/operators/onnx__Gather.html",
        },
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
            "testcase": "dynamic_slice_one_row",
            "callable": lambda x, i: x[i],
            "input_values": [
                np.arange(24, dtype=np.float32).reshape(4, 6),
                np.asarray(-9, dtype=np.int32),
            ],
            "post_check_onnx_graph": EG(["Clip -> Gather:6"], no_unused_inputs=True),
        },
        {
            "testcase": "dynamic_slice_position_and_window",
            "callable": lambda x, i, j: x[i, 1:3, j],
            "input_values": [
                np.arange(60, dtype=np.float32).reshape(3, 4, 5),
                np.asarray(2, dtype=np.int32),
                np.asarray(7, dtype=np.int32),
            ],
            "post_check_onnx_graph": EG(
                ["Gather:4x5 -> Gather:4 -> Slice:2"], no_unused_inputs=True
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
    def lower(self, ctx: LoweringContextProtocol, eqn: JaxprEqn) -> None:
        operand_var, *start_vars = eqn.invars
        result = _emit_dynamic_slice(
            ctx,
            ctx.require_value_for_var(operand_var),
            tuple(operand_var.aval.shape),
            start_vars,
            tuple(eqn.params["slice_sizes"]),
        )
        ctx.bind_value_for_var(eqn.outvars[0], result)
