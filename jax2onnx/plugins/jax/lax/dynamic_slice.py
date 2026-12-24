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
from jax2onnx.plugins.jax.lax._slice_bounds import emit_slice, is_at_most


def _emit_dynamic_slice(
    ctx: LoweringContextProtocol,
    x: ir.Value,
    shape: tuple[Any, ...],
    start_vars: Sequence[Any],
    sizes: tuple[Any, ...],
) -> ir.Value:
    """Slice ``x`` at start indices that JAX moves so that the slice stays inside."""
    axes = [
        axis
        for axis, (total, size) in enumerate(zip(shape, sizes, strict=True))
        if total != size
    ]
    known: list[Any] = [0] * len(shape)
    for axis in axes:
        (start,) = ctx.known_integers(start_vars[axis]) or (None,)
        limit = shape[axis] - sizes[axis]
        if isinstance(start, int) and isinstance(limit, int):
            start = min(max(start, 0), limit)
        elif start is not None and not (
            is_at_most(0, start) and is_at_most(start, limit)
        ):
            start = None
        known[axis] = start
    if all(start is not None for start in known):
        ends = [start + size for start, size in zip(known, sizes, strict=True)]
        return emit_slice(ctx, x, shape, known, ends, result_shape=sizes)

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
